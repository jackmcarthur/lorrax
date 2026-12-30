"""FFI SlabIO backend — collective MPI-IO via ``ffi.io``.

Platform-agnostic: ``ffi_loader`` binds ``liblorrax_ffi*.so`` for CUDA, ROCm,
and host CPU under the same target strings. Every operation derives per-rank
hyperslab offsets from the JAX array's ``NamedSharding`` plus ``offset``.
"""
from __future__ import annotations

import functools
import itertools
import math
import os
import threading
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax import shard_map
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from common.collectives import (all_ranks_unwind, device_put_process_local,
                                device_put_process_local_cached,
                                device_put_process_tiles,
                                rank0_transaction)
from common.log import get_logger, message as log_message
from runtime import debug_print_enabled
from runtime.padding import authenticate_padded_axis, padded_axis

from . import h5_journal as _journal
from .commit_state import _resolve_striping, open_h5_settled, size_aware_stripe_policy

log = get_logger(__name__)

_J_FFI = "ffi"
_J_H5PY = "h5py"


def _rank0() -> bool:
    return jax.process_index() == 0


_DVS_LARGE_READ_BYTES = 512 << 20
_LARGE_READ_LAYOUT_BYTES = 1 << 30
_READ_HEARTBEAT_SECONDS = 60.0
_READ_LAYOUT_ANNOUNCED: set[str] = set()

from runtime.env_flags import env_bool as _env_flag  # noqa: F401


def _close_log_level() -> int:
    """Return 0=quiet production close or 2=driver debug detail."""
    return 2 if debug_print_enabled() else 0


def file_stripe_layout(path: str) -> tuple[int, int] | None:
    """Return ``(stripe_count, stripe_size_bytes)`` from the ``lustre.lov`` xattr, or ``None``."""
    try:
        import struct
        raw = os.getxattr(str(path), "lustre.lov")
        magic = struct.unpack_from("<I", raw, 0)[0]
        # lov_user_md_v1/v3: magic, pattern, 16-byte object id, then
        # u32 stripe_size and u16 stripe_count.
        if magic not in (0x0BD10BD0, 0x0BD30BD0):
            return None
        size, count = struct.unpack_from("<IH", raw, 24)
        return int(count), int(size)
    except Exception:
        return None


def _announce_read_layout(path: str) -> None:
    """Report a large input's actual Lustre layout once per process/path."""
    if not _rank0():
        return
    canonical = os.path.realpath(os.path.abspath(path))
    if canonical in _READ_LAYOUT_ANNOUNCED:
        return
    try:
        nbytes = int(os.path.getsize(path))
    except OSError:
        nbytes = -1
    if not debug_print_enabled() and nbytes < _DVS_LARGE_READ_BYTES:
        return
    _READ_LAYOUT_ANNOUNCED.add(canonical)
    if nbytes >= _DVS_LARGE_READ_BYTES:
        try:
            from .paths import dvs_reason
            why_dvs = dvs_reason(canonical)
        except Exception:  # noqa: BLE001
            why_dvs = None
        if why_dvs:
            gb = nbytes / float(1 << 30)
            log.warning(
                f"{os.path.basename(path)} ({gb:.2f} GiB) resolves onto CFS/DVS "
                f"({why_dvs}); collective MPI-IO reads over DVS serialize at stripe "
                "width 1 and stall WFN/restart loads — stage large inputs onto "
                "Lustre $SCRATCH",
                extra=log_message(
                    "slabio_dvs_large_read",
                    found=("input_path", f"{canonical} ({gb:.2f} GiB, DVS)"),
                    fix="stage large WFN.h5 / restart files onto Lustre $SCRATCH "
                        "before launching compute jobs"))
    if not debug_print_enabled() and nbytes < _LARGE_READ_LAYOUT_BYTES:
        return
    layout = file_stripe_layout(path)
    if layout is None:
        log.debug(
            f"  [SlabIO.phdf5_ffi] {os.path.basename(path)} mode=r "
            f"bytes={nbytes if nbytes >= 0 else 'UNKNOWN'} "
            "file stripe layout=UNKNOWN (no plain lustre.lov layout: not "
            "Lustre, or a composite layout); "
            "collective read aggregation cannot be predicted")
        return
    count, unit = layout
    ranks = int(jax.process_count())
    cb_nodes = min(int(count), ranks)
    log.debug(
        f"  [SlabIO.phdf5_ffi] {os.path.basename(path)} mode=r "
        f"bytes={nbytes if nbytes >= 0 else 'UNKNOWN'} "
        f"file stripe_count={count} stripe_size={unit} B "
        f"cb_nodes={cb_nodes}/{ranks} (the file's inode, not write policy).")
    if count == 1 and ranks > 1:
        log.warning(
            f"{os.path.basename(path)}: one-stripe inode forces cb_nodes=1 and a "
            "single read aggregator at every rank count",
            extra=log_message(
                "slabio_one_stripe_read",
                found=("stripe_count", f"1 on {ranks} ranks"),
                fix="create the destination directory with the intended layout "
                    "before producing the file, or make a separately "
                    "authenticated migrated copy"))


@contextmanager
def _large_read_progress(path: str, name: str, *, global_bytes: int,
                         local_bytes: int):
    """Make a large H5Dread distinguishable from a frozen process, without waiting for it.

    Rank 0, a read of at least ``_LARGE_READ_LAYOUT_BYTES`` (``global_bytes``): START at
    dispatch, then a daemon thread polls the result (``is_ready``: no stream synchronization)
    and prints PROGRESS every ``_READ_HEARTBEAT_SECONDS`` and COMPLETE once the bytes have
    landed (elapsed from dispatch).  Yields ``watch(result)``; the read is never waited for
    here, so the caller's thread runs on.  A dispatch that raises prints FAILED.
    """
    pending: list = []
    if not _rank0() or int(global_bytes) < _LARGE_READ_LAYOUT_BYTES:
        yield pending.append
        return

    started = time.monotonic()
    label = f"{os.path.basename(path)}:{name}"
    log.info(
        f"  [SlabIO.read] START {label} global_bytes={int(global_bytes)} "
        f"local_bytes={int(local_bytes)}")
    try:
        yield pending.append
    except BaseException:
        log.info(f"  [SlabIO.read] FAILED {label} elapsed={time.monotonic() - started:.1f} s")
        raise

    def landed() -> None:
        delay, beat = 1e-3, started + _READ_HEARTBEAT_SECONDS
        while True:
            try:
                if all(r.is_ready() for r in pending):
                    break
            except RuntimeError:
                break
            now = time.monotonic()
            if now >= beat:
                beat = now + _READ_HEARTBEAT_SECONDS
                log.info(
                    f"  [SlabIO.read] PROGRESS {label} "
                    f"elapsed={now - started:.1f} s; "
                    "collective H5Dread has not returned")
            time.sleep(delay)
            delay = min(2 * delay, 0.25)
        pending.clear()
        log.info(
            f"  [SlabIO.read] COMPLETE {label} "
            f"elapsed={time.monotonic() - started:.1f} s")

    threading.Thread(target=landed, name="lorrax-slabio-read-progress",
                     daemon=True).start()


_PENDING_EXPECTED_BYTES = threading.local()


@contextmanager
def _with_expected_bytes(expected_bytes: int | None):
    """Thread-local carrier so both FFI and serial ``mode='w'`` opens honor ``expected_bytes``."""
    prev = getattr(_PENDING_EXPECTED_BYTES, "value", None)
    _PENDING_EXPECTED_BYTES.value = (
        None if expected_bytes is None else max(0, int(expected_bytes))
    )
    try:
        yield
    finally:
        _PENDING_EXPECTED_BYTES.value = prev


def _replace_inode_for_write(
    path: str,
    *,
    expected_bytes: int | None = None,
    mode: str = "w",
) -> tuple[int, int] | None:
    """Rank-0 unlink (+ optional Lustre pre-stripe) + barrier so ``mode='w'`` replaces the inode."""
    if mode != "w":
        raise RuntimeError(
            f"SlabIO: refusing _replace_inode_for_write for mode={mode!r} on {path!r}; "
            "only mode='w' may unlink/replace an existing file."
        )
    eff_expected = (
        max(0, int(expected_bytes))
        if expected_bytes is not None
        else getattr(_PENDING_EXPECTED_BYTES, "value", None)
    )
    stripe_box: list = [None]

    def _replace():
        if os.path.lexists(path):
            if os.path.islink(path):
                try:
                    target = os.readlink(path)
                except OSError:
                    target = "<unreadable>"
                log.info(f"  [SlabIO] mode='w': {path} is a symlink -> "
                         f"{target!r}; removing the LINK — the new file is "
                         f"created at {path}, not at the old target.")
            try:
                os.remove(path)
            except OSError as e:
                raise OSError(
                    f"SlabIO mode='w': could not replace existing file "
                    f"{path!r}: {e}.  Refusing to open with H5F_ACC_TRUNC "
                    f"instead — truncation reuses the inode, so the file "
                    f"would silently keep its existing Lustre stripe layout "
                    f"and ignore the striping_factor/striping_unit hints "
                    f"(the 1-stripe single-OST defect, job 7876423).  "
                    f"Delete the file or fix its permissions, then rerun."
                ) from e
        if eff_expected is not None:
            from .commit_state import prestripe_new_file
            stripe_box[0] = prestripe_new_file(
                path,
                expected_bytes=int(eff_expected),
                nranks=int(jax.process_count()),
            )

    rank0_transaction(path, stage="slab_io_replace_inode", write=_replace)
    return stripe_box[0]


_SHARED_DIRS: set[str] = set()


def _assert_shared_directory(path: str) -> None:
    """Refuse a multi-process write into a directory the ranks do not share.

    In a node-local directory each node's ranks write their own partial file
    and rank 0 commits node 0's copy alone.  Once per directory, rank 0 writes
    a nonce file, every rank reads it back, and the ranks agree on the result.
    Every rank must call.  The directory is ``path``'s as given, which every
    rank must pass alike, so the agreement keys and the cache match across
    ranks even where the string resolves to different storage.
    """
    directory = os.path.dirname(path) or "."
    if jax.process_count() == 1 or directory in _SHARED_DIRS:
        return
    import secrets
    import socket
    from common.collectives import agree_io_error, rank0_transaction

    def _write():
        nonce = secrets.token_hex(16)
        with open(os.path.join(directory, f".lorrax-shared-{nonce}"), "w") as f:
            f.write(nonce)
        return nonce

    nonce = rank0_transaction(directory, stage="SlabIO.shared_directory/nonce",
                              write=_write, return_value=True)
    probe = os.path.join(directory, f".lorrax-shared-{nonce}")
    try:
        with open(probe) as f:
            seen = f.read()
    except OSError:
        seen = None
    error = None if seen == nonce else OSError(
        f"rank {jax.process_index()} on {socket.gethostname()} cannot read the "
        "nonce rank 0 wrote: this directory is not one filesystem for every "
        "rank. Put the run directory on a filesystem every node mounts "
        "($SCRATCH, CFS), not /tmp or node-local NVMe")
    try:
        agree_io_error(error, path=directory, stage="SlabIO.shared_directory")
    finally:
        if _rank0():
            try:
                os.remove(probe)
            except OSError:
                pass
    _SHARED_DIRS.add(directory)


# Live MPI world size vs jax.process_count() guard (catches PMI-mismatched singleton MPI).
_MPI_WORLD_VERDICT: dict[str, tuple[str, str]] = {}


def _mpi_world_verdict(mpi_size, proc_count, probe_detail, *,
                       tier="PHDF5_FFI"):
    """Pure decision function for the MPI-world guard: ``('ok'|'unprobed'|'refuse', msg)``."""
    if mpi_size is None:
        msg = (f"SlabIO {tier}: could not verify the MPI world size "
               f"({probe_detail}).  jax.process_count()={proc_count}; if the "
               f"launcher's PMI flavour does not match this MPI stack every "
               f"rank gets a private singleton MPI_COMM_WORLD and the "
               f"collective write silently degrades to {proc_count} "
               f"unsynchronised writers on one file.")
        return "unprobed", msg
    if int(mpi_size) == int(proc_count):
        return "ok", (f"MPI_Comm_size={mpi_size} == "
                      f"jax.process_count()={proc_count} ({probe_detail})")
    return "refuse", (
        f"SlabIO {tier}: MPI_Comm_size(MPI_COMM_WORLD)={mpi_size} but "
        f"jax.process_count()={proc_count} ({probe_detail}).  This context "
        f"would derive {proc_count} distinct per-rank hyperslabs and hand "
        f"them to a communicator of {mpi_size} process(es), so the "
        f"'collective' write has no collective in it: every rank writes "
        f"alone, nothing synchronises the HDF5 metadata, and the result is "
        f"wrong-with-rc=0 whenever two ranks touch one chunk.  The usual "
        f"cause is the launcher's PMI flavour: on Perlmutter/Cray MPICH use "
        f"`srun --mpi=cray_shasta`, NOT --mpi=pmi2.  Refused identically on "
        f"every rank, with NO downgrade: CLAIMS 68 measured "
        f"that proceeding here yields bit-exact-looking output at rc=0 "
        f"from a wholly broken MPI, so there is nothing safe to downgrade "
        f"to.  Fix the launcher.")


def _probe_mpi_world_size():
    """``(size, detail)`` from the live MPI, or ``(None, why-not)``.

    Reads the ALREADY-INITIALISED MPI that ``open_file`` just brought up
    (``context.cc::ensure_mpi_initialized``); it never initialises MPI
    itself, so it cannot perturb the bring-up it is auditing.
    """
    import ctypes
    cands = [(None, "global symbol table")]
    cands += [(s, s) for s in ("libmpi.so.12", "libmpi.so.40", "libmpi.so")]
    last = "no libmpi found"
    for so, label in cands:
        try:
            lib = ctypes.CDLL(so)
        except OSError as e:
            last = f"{label}: {e}"
            continue
        if not hasattr(lib, "MPI_Comm_size"):
            last = f"{label}: no MPI_Comm_size symbol"
            continue
        try:
            flag = ctypes.c_int(0)
            if lib.MPI_Initialized(ctypes.byref(flag)) != 0:
                last = f"{label}: MPI_Initialized failed"
                continue
            if not flag.value:
                return None, f"{label}: MPI not initialized at this point"
            size = ctypes.c_int(-1)
            # ABI is detected by SYMBOL PRESENCE, never by trial call: with
            # the flavours swapped, MPI_Comm_size does not return an error —
            # Open MPI dereferences the MPICH integer handle 0x44000000 as a
            # pointer and SEGFAULTS (measured: Ubuntu OpenMPI 4.1/libmpi.so.40,
            # cloud-lane bring-up 2026-08-26, crash in MPI_Comm_size+0x3c
            # "Address not mapped").  ompi_mpi_comm_world existing in the
            # library is what makes it Open MPI; its absence is what permits
            # the MPICH-handle call.
            try:
                addr = ctypes.addressof(
                    ctypes.c_void_p.in_dll(lib, "ompi_mpi_comm_world"))
            except (ValueError, AttributeError):
                addr = None
            if addr is not None:
                # Open MPI ABI: MPI_COMM_WORLD is &ompi_mpi_comm_world.
                if lib.MPI_Comm_size(ctypes.c_void_p(addr),
                                     ctypes.byref(size)) == 0 \
                        and size.value > 0:
                    return size.value, f"{label}, Open MPI ABI"
                last = f"{label}: MPI_Comm_size returned no usable size (Open MPI ABI)"
                continue
            # MPICH ABI: MPI_COMM_WORLD is the integer handle 0x44000000.
            comm = ctypes.c_int(0x44000000)
            if lib.MPI_Comm_size(comm, ctypes.byref(size)) == 0 \
                    and size.value > 0:
                return size.value, f"{label}, MPICH ABI"
            last = f"{label}: MPI_Comm_size returned no usable size"
        except (AttributeError, OSError) as e:
            last = f"{label}: {type(e).__name__}: {e}"
    return None, last


def _assert_mpi_world(mesh, *, mpi_size=None, probe_detail=None,
                      tier="PHDF5_FFI") -> None:
    """Refuse a collective context whose MPI world is not the JAX world.

    Runs ONCE per process per tier, at that tier's first collective open —
    the answer cannot change afterwards, and the ctypes probe costs one
    call.  A caller that already holds the authoritative communicator
    (``_MpiHostBackend`` has mpi4py's ``COMM_WORLD``) passes ``mpi_size``
    and ``probe_detail`` instead, skipping the probe: same comparison,
    one less ABI guess.
    """
    if tier not in _MPI_WORLD_VERDICT:
        if mpi_size is None:
            mpi_size, probe_detail = _probe_mpi_world_size()
        _MPI_WORLD_VERDICT[tier] = _mpi_world_verdict(
            mpi_size, jax.process_count(), probe_detail, tier=tier)
    verdict, msg = _MPI_WORLD_VERDICT[tier]
    if verdict == "refuse":
        import sys
        sys.__stderr__.write(
            f"[SlabIO ERROR rank={jax.process_index()}] {msg}\n")
        sys.__stderr__.flush()
        raise RuntimeError(msg)
    if verdict == "unprobed":
        log.warning(f"[SlabIO] {msg}",
                    extra=log_message("slabio_mpi_world_unprobed"))


# ---------------------------------------------------------------------------
# Availability — one probe, one refusal, no tiers
# ---------------------------------------------------------------------------
#: Where the contract is written down.  Quoted by the refusal: a refusal
#: that does not name its doc sends the reader to grep.
_SLAB_IO_DOC = "docs/architecture/slab_io.md#contract"

#: Fix prose per FAILED PROBE, keyed by the stage the chain stopped at,
#: because that is what decides the repair — and ``probe_target``'s three
#: states are three DIFFERENT repairs, which is why the refusal quotes its
#: reason verbatim rather than reducing it to a bool.
_SLAB_IO_FIX = {
    "loader": (
        "the FFI loader itself did not import, so no probe ever ran.  "
        "Check that the LORRAX environment is loaded (via the LORRAX module, "
        "lorrax-env.sh from config/perlmutter/install_deps.sh, or "
        "PYTHONPATH=<lorrax>/src) before looking at any library."),
    "probe": (
        "probe_target's reason above is three-way, and each state is a "
        "DIFFERENT repair:\n"
        "            * 'unknown target'      -- this platform's library "
        "never carried the handler.  Rebuild it (CUDA leg "
        "bash config/perlmutter/build_ffi_cuda.sh, CPU leg "
        "bash config/perlmutter/build_ffi_host.sh, or full install "
        "bash config/perlmutter/install_deps.sh).\n"
        "            * 'could not be loaded' -- the .so may be perfectly "
        "good; the loader could not open it.  Fix LD_LIBRARY_PATH or the "
        "site module/venv closure, and inspect ldd on a compute node "
        "(slab_io.md, Failure modes).\n"
        "            * 'does not export'     -- a stale .so is first on "
        "the path.  Read the closure/verification metadata beside it "
        "and compare with the build you meant to be running."),
    "mpi": (
        "the write handler IS present; MPI could not bootstrap, which is a "
        "LAUNCHER fact and not a library one.  Launch under a "
        "PMI-providing launcher: on Perlmutter that is `srun` with Cray "
        "MPICH's native PMI (`--mpi=cray_shasta` / site default; pmi2 and "
        "pmix both yield singleton MPI against Cray MPICH).  A bare "
        "`python3` inside an salloc has every SLURM variable and no PMI "
        "server, and is not a supported multi-rank launch."),
}

#: PMI/PMIx/PALS variable spellings a launcher (srun --mpi=cray_shasta/pmi2/pmix,
#: mpiexec.hydra, mpirun) leaves in the environment.  Prefix-matched so the
#: versioned PMIx names (PMIX_SERVER_URI21, ...) and Cray PALS variables
#: (PALS_APID, PALS_RANKID, ...) are covered.  Plain SLURM batch variables
#: (SLURM_JOB_ID etc.) are deliberately NOT in this list: a bare ``python``
#: inside an sbatch allocation has all of those and still no PMI server to
#: register with — that is exactly the failing launch shape.
_MPI_LAUNCHER_ENV_PREFIXES = ("PMI_", "PMIX_", "PALS_")
_MPI_LAUNCHER_ENV_VARS = ("HYDI_CONTROL_FD",)

#: Thread-local set of canonical read-only paths already settled and
#: commit-checked by the caller (e.g. ``WfnLoader`` on external ``WFN.h5``),
#: used by :func:`prechecked_ro_open` to avoid a redundant serial ``h5py``
#: reopen + all-rank barrier immediately before collective ``H5Fopen``.
_PRECHECKED_RO = threading.local()


@contextmanager
def prechecked_ro_open(path: str):
    """Mark ``path`` as already settled & commit-checked for a ``mode='r'`` open."""
    key = os.path.realpath(os.path.abspath(os.fspath(path)))
    active = getattr(_PRECHECKED_RO, "paths", None)
    if active is None:
        active = set()
        _PRECHECKED_RO.paths = active
    added = key not in active
    if added:
        active.add(key)
    try:
        yield
    finally:
        if added:
            active.discard(key)


def _is_prechecked_ro(path: str) -> bool:
    active = getattr(_PRECHECKED_RO, "paths", None)
    if not active:
        return False
    return os.path.realpath(os.path.abspath(os.fspath(path))) in active


def _mpi_already_initialized() -> bool:
    """True when MPI is already initialized in this process (zero subprocess).

    Inspects only the process's already-mapped global symbol table
    (``ctypes.CDLL(None)``) so it never loads a foreign ``libmpi`` and never
    calls ``MPI_Init`` (which can ``abort()`` on PMI-less Intel MPI launches).
    """
    import ctypes
    try:
        lib = ctypes.CDLL(None)
        fn = getattr(lib, "MPI_Initialized", None)
        if fn is None:
            return False
        flag = ctypes.c_int(0)
        return fn(ctypes.byref(flag)) == 0 and bool(flag.value)
    except OSError:
        return False

#: ``(ok, stage, reason)`` from the first probe in this process.  The answer
#: cannot change afterwards and the probe can cost a subprocess, so it runs
#: once.
_AVAILABILITY: "tuple[bool, str, str] | None" = None


def _mpi_launcher_env() -> "str | None":
    """The first launcher PMI/PMIx variable present, else None."""
    for name in _MPI_LAUNCHER_ENV_VARS:
        if os.environ.get(name):
            return name
    for name in sorted(os.environ):
        if name.startswith(_MPI_LAUNCHER_ENV_PREFIXES):
            return name
    return None


def _mpi_singleton_probe(child_code: str, what: str,
                         argv_extra=(), timeout_s: float = 60.0
                         ) -> tuple[bool, str]:
    """``(ok, reason)`` — run ``child_code`` in a THROWAWAY subprocess.

    Why a subprocess: on a bare launch (no PMI environment) whether
    ``MPI_Init_thread`` works as a singleton is a property of the MPI
    stack, and on the production stack it does not fail catchably — Intel
    MPI 2020 calls ``abort()`` inside ``MPIR_pmi_init`` (job 7884926), so
    an in-process probe kills the run it was meant to protect.  The child
    runs exactly the init the tier would run; the probe survives the
    child's death.  Only reached on the bare-launch path, so the ~1 s
    child never costs a production srun/mpirun start anything.

    Never raises.  A hung child (the init blocking rather than aborting)
    is killed at ``timeout_s`` and reported as not bootstrappable — the
    conservative direction.
    """
    import subprocess
    import sys
    try:
        res = subprocess.run(
            [sys.executable, "-c", child_code, *argv_extra],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return False, (f"the singleton {what} probe hung for {timeout_s:.0f} s "
                       f"and was killed")
    except Exception as exc:                          # pragma: no cover
        return False, (f"the singleton {what} probe could not run "
                       f"({type(exc).__name__}: {exc})")
    if res.returncode == 0:
        return True, f"singleton {what} succeeded in a probe subprocess"
    return False, (f"singleton {what} exited rc={res.returncode} in a probe "
                   f"subprocess (Intel MPI aborts in MPIR_pmi_init on a "
                   f"PMI-less launch)")


def _probe_mpi_bootstrap(platform: str) -> tuple[bool, str]:
    """``(bootstrappable, how)`` for this tier's own MPI init.

    If MPI is already initialized in this process (e.g. eager driver bring-up
    via ``phdf5_init_mpi()``) or a launcher PMI/PMIx/PALS environment is
    present, bootstrap is settled immediately with zero subprocess fork.
    Otherwise probe the exact call the tier would make (``lrx_phdf5_init_mpi``
    in the loaded .so) in a throwaway subprocess; see
    :func:`_mpi_singleton_probe`.

    NOTE what this does and does not prove.  A PMI environment proves a
    launcher registered this process; it does NOT prove the PMI flavour
    matches the MPI library.  A mismatch (``srun --mpi=pmi2`` against
    Cray MPICH) yields singleton MPI — every rank sees
    ``MPI_Comm_size()==1`` — which no probe here detects.  That one is
    caught later and unconditionally by :func:`_assert_mpi_world`, at the
    first collective open, against the LIVE communicator.
    """
    if _mpi_already_initialized():
        return True, "MPI already initialized in process"
    var = _mpi_launcher_env()
    if var is not None:
        return True, f"launcher PMI environment present ({var})"
    try:
        from ffi.common.ffi_loader import loaded_lib_path
        so = loaded_lib_path(platform)
    except Exception as exc:                          # pragma: no cover
        return False, f"ffi_loader unavailable ({type(exc).__name__}: {exc})"
    if not so:
        return False, (f"no loaded {platform} FFI library to probe MPI init "
                       f"with")
    from ffi.common.ffi_loader import LEGS
    sym = "lrx_phdf5_init_mpi" + (LEGS[platform].c_abi_suffix if platform in LEGS else "")
    child = (
        "import ctypes, sys\n"
        "lib = ctypes.CDLL(sys.argv[1], mode=ctypes.RTLD_GLOBAL)\n"
        "fn = getattr(lib, sys.argv[2], None)\n"
        "if fn is None:\n"
        "    raise SystemExit(f'missing {sys.argv[2]} in {sys.argv[1]}')\n"
        "fn()\n"
    )
    return _mpi_singleton_probe(child, f"MPI_Init_thread ({platform} FFI)",
                                argv_extra=(so, sym))


def _default_ffi_platform() -> str:
    """The FFI library key of this process's devices, from their vendor
    (``lxkit.device_vendor``); a vendor without a library passes through."""
    from lxkit import FFI_PLATFORM_MAP, device_vendor
    vendor = device_vendor(jax.devices()[0])
    return FFI_PLATFORM_MAP.get(vendor, vendor)


def probe_availability(platform: str | None = None) -> tuple[bool, str, str]:
    """``(ok, stage, reason)`` — check phdf5 write handlers and MPI bootstrap (cached)."""
    global _AVAILABILITY
    if _AVAILABILITY is not None:
        return _AVAILABILITY
    if platform is None:
        platform = _default_ffi_platform()
    stage, reason = "probe", "ffi.common.ffi_loader import failed"
    try:
        from ffi.common.ffi_loader import probe_target
        ok, reason = probe_target("lorrax_phdf5_write", platform)
        if ok:
            ok, reason = probe_target("lorrax_phdf5_write_independent", platform)
    except Exception as exc:                          # pragma: no cover
        ok, stage, reason = False, "loader", f"{type(exc).__name__}: {exc}"
    if ok:
        mpi_ok, mpi_how = _probe_mpi_bootstrap(platform)
        if not mpi_ok:
            ok, stage = False, "mpi"
            reason = (f"the {platform} FFI exports the write handler but MPI "
                      f"cannot bootstrap in this process: {mpi_how}")
        else:
            reason = f"{reason}; MPI can bootstrap ({mpi_how})"
    _AVAILABILITY = (bool(ok), stage, reason)
    return _AVAILABILITY


def probe_read_availability(platform: str | None = None) -> tuple[bool, str]:
    """``(ok, reason)`` — uncached probe of ``lorrax_phdf5_read_kchunk_union`` on ``platform``."""
    if platform is None:
        platform = _default_ffi_platform()
    try:
        from ffi.common.ffi_loader import probe_target
        return probe_target("lorrax_phdf5_read_kchunk_union", platform)
    except Exception as exc:                          # pragma: no cover
        return False, (f"ffi.common.ffi_loader is unavailable "
                       f"({type(exc).__name__}: {exc})")


def assert_available(platform: str | None = None) -> None:
    """Refuse, naming the failed probe stage, if the tile phdf5 path cannot run here."""
    ok, stage, reason = probe_availability(platform)
    if ok:
        return
    raise RuntimeError(
        "\n*** SlabIO REFUSED: this stack cannot write one tile per rank. "
        "***\n"
        f"  rule    one rank writes one tile, and nothing larger than one "
        f"rank's tile is ever materialised (owner ruling 2026-08-05).  "
        f"There is exactly one transport that does this and it is not "
        f"available here.\n"
        f"  got     probe stage '{stage}': {reason}\n"
        f"          [{_slab_io_geometry()}]\n"
        f"  wanted  the platform FFI library exports 'lorrax_phdf5_write' "
        f"and 'lorrax_phdf5_write_independent' AND MPI_Init_thread succeeds "
        f"in this process.\n"
        f"  fix     {_SLAB_IO_FIX.get(stage, _SLAB_IO_FIX['probe'])}\n"
        f"  doc     {_SLAB_IO_DOC}")


def _slab_io_geometry() -> str:
    """One-line process/device/Slurm geometry string for refusal messages."""
    parts = []
    try:
        parts.append(f"processes={jax.process_count()}")
        parts.append(f"devices={jax.device_count()}")
        parts.append(f"local_devices={jax.local_device_count()}")
    except Exception:                                 # pragma: no cover
        parts.append("jax process/device counts unavailable")
    for _k in ("SLURM_JOB_NUM_NODES", "SLURM_NNODES", "SLURM_NTASKS"):
        _v = os.environ.get(_k)
        if _v:
            parts.append(f"{_k}={_v}")
    return ", ".join(parts)


def mesh_divisible_shape(shape, mesh, partition_spec) -> tuple[int, ...]:
    """``shape`` rounded UP so it is shardable by ``partition_spec``.

    The one place the rounding rule lives.  ``read_slab`` applies it when
    a caller omits ``shape``, which is what makes the easy call the
    correct call — see :meth:`SlabIO.read_slab`.  Exposed because a
    caller that must ALLOCATE a matching buffer (a consumer padding its
    own μ extent) needs the same number and must not re-derive it.
    """
    axis_count_per_dim, axis_flat = _sharding_to_axis_info(
        NamedSharding(mesh, partition_spec), len(shape))
    out = [int(s) for s in shape]
    flat = 0
    for d in range(len(out)):
        n_ax = axis_count_per_dim[d]
        if n_ax <= 0:
            continue
        div = 1
        for k in range(n_ax):
            div *= int(mesh.shape[mesh.axis_names[axis_flat[flat + k]]])
        flat += n_ax
        out[d] = padded_axis(
            out[d], div, name=f"SlabIO dimension {d}").carrier
    return tuple(out)


def _sharding_to_axis_info(
    sharding: NamedSharding, ndim: int,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Encode a NamedSharding's per-dim axis lists for the FFI attrs.

    Returns ``(axis_count_per_dim, axis_flat)``:
      - axis_count_per_dim[d]: number of mesh axes sharding dim d
        (0 = replicated).
      - axis_flat: concatenation of per-dim axis index lists, in dim
        order, each list preserving JAX's leftmost-is-slowest order.

    JAX canonicalises ``PartitionSpec(None, None)`` to
    ``PartitionSpec()``, so iterate by the array's ndim and treat
    missing trailing entries as ``None``.
    """
    axis_names = list(sharding.mesh.axis_names)
    spec = list(sharding.spec)
    counts: list[int] = []
    flat: list[int] = []
    for i in range(ndim):
        s = spec[i] if i < len(spec) else None
        if s is None:
            counts.append(0)
        elif isinstance(s, str):
            if s not in axis_names:
                raise ValueError(
                    f"sharding spec dim {i}: axis '{s}' not in mesh "
                    f"axis_names {axis_names}")
            counts.append(1)
            flat.append(axis_names.index(s))
        elif isinstance(s, (list, tuple)):
            counts.append(len(s))
            for a in s:
                if a not in axis_names:
                    raise ValueError(
                        f"sharding spec dim {i}: axis '{a}' not in mesh "
                        f"axis_names {axis_names}")
                flat.append(axis_names.index(a))
        else:
            raise ValueError(f"unrecognised spec element at dim {i}: {s!r}")
    return tuple(counts), tuple(flat)


def _replicated_sharding(mesh: Mesh, ndim: int) -> NamedSharding:
    """All-None PartitionSpec on `mesh` for an ndim-D array."""
    return NamedSharding(mesh, P(*([None] * ndim)))


def _onto_handle_mesh(A: jax.Array, mesh: Mesh, name: str) -> jax.Array:
    """An operand that is not ``NamedSharding`` on the handle's mesh, put there
    without an all-gather, or refused (decisions 2026-08-05: an allgather is a
    refusal).

    * Every process already holds all of ``A`` (host numpy, a single-device or
      process-local array, a replicated array): it is staged replicated from
      this process's own copy, with no collective.  This is the O(global)
      exception of ``docs/architecture/slab_io.md#contract``; the staging is
      process-local because ``jax.device_put`` of a host operand to a
      replicated sharding pays a hidden ``assert_equal`` all-gather of
      ``P x A.nbytes`` (LORRAX_CHECK_REPLICA=1 re-arms it).
    * A sharded operand on a mesh over the same devices in the same order,
      differing only in axis names (the converged Fe SC ``sigma_mnk.h5``
      write, 2026-09-19): relabelled onto the handle's mesh, each device
      keeping its own shard, so nothing moves.
    * Anything else spans devices this process cannot address, and writing it
      would gather the whole array to every process's host: refused.
    """
    if (getattr(A, "is_fully_addressable", True)
            or getattr(A, "is_fully_replicated", False)):
        return device_put_process_local(
            A, _replicated_sharding(mesh, A.ndim))
    sh = A.sharding
    src = getattr(sh, "mesh", None)
    if (isinstance(sh, NamedSharding) and src.devices.shape == mesh.devices.shape
            and [d.id for d in src.devices.flat] == [d.id for d in mesh.devices.flat]):
        rename = dict(zip(src.axis_names, mesh.axis_names))
        spec = P(*(None if e is None else
                   tuple(rename[a] for a in e) if isinstance(e, tuple) else rename[e]
                   for e in sh.spec))
        target = NamedSharding(mesh, spec)
        if target.devices_indices_map(A.shape) == sh.devices_indices_map(A.shape):
            return jax.make_array_from_single_device_arrays(
                A.shape, target, [s.data for s in A.addressable_shards])
    raise ValueError(
        f"GATE slab_io_foreign_mesh: write_slab {name!r} got a {tuple(A.shape)} "
        f"{A.dtype} operand sharded {sh} that is not on the handle's mesh "
        f"{dict(mesh.shape)} and spans devices this process cannot address; "
        f"writing it would gather {A.nbytes / 2**30:.3g} GiB to every process's "
        f"host.  want: the operand sharded on the handle's mesh (or on a mesh over "
        f"the same devices in the same order).  fix: produce it on the run's "
        f"mesh_xy, or, for an O(1) array, gather it at the call site with "
        f"common.collectives.gather_to_host.  doc: docs/architecture/slab_io.md#contract.")


def _commit_zeros(sharding, count):
    """``zeros(count, int32)`` at ``sharding``, the commit-state initializer of a write open."""
    return device_put_process_local_cached(np.zeros((int(count),), dtype=np.int32), sharding)


# ---------------------------------------------------------------------------
# File-order writes -- how every slab leaves this process
# ---------------------------------------------------------------------------
#
# A rank's share of a tile-sharded slab (a face (q, mu_X, nu_Y) block, a
# G-sharded wavefunction window) is thousands of short strided runs, which
# only two-phase collective MPI-IO writes efficiently -- and two-phase
# aggregation is itself the ceiling (A2, 2026-09-25, P16 on Lustre: the
# production bank shape 2.0 GB/s collective vs 2.8 GB/s as file-order row
# blocks written independently; a WFN_qp window 2.6 vs 4.2 GB/s).  So each
# write is redistributed on device into file-order row blocks -- rank r holds
# rows [r*h, (r+1)*h) of a split axis, every later axis whole, one long
# contiguous file run per rank -- and written independently.  Bounded: the
# redistribution goes one piece at a time, each at most
# ``_FILE_ORDER_PIECE_BYTES`` per rank, so with the lane's queued writes and
# XLA's reshard transient the added staging stays near 256 MiB per rank.
# The bytes that reach the file are the same.

#: Per-rank bytes of one file-order piece (write staging cap; matches
#: ``kMaxRetainedPinnedStaging = 64 MiB`` in current C++ ``phdf5/context.cc``
#: to avoid ``cudaFreeHost`` churn with ``FFI_CPP_DIFF = 0``. Phase B C++ will
#: raise this to 256-512 MiB x 2 ping-pong staging).
_FILE_ORDER_PIECE_BYTES = 64 << 20
_FILE_ORDER_WRITE_MAX_BYTES = 64 << 20
#: Phase A read piece ceiling matching ``kReadRetainBudget = 256 MiB`` in
#: current C++ ``phdf5/context.cc`` (zero ``cudaFreeHost`` churn, ``FFI_CPP_DIFF = 0``).
_FILE_ORDER_READ_MAX_BYTES = 256 << 20
#: Pure-host ``O_DIRECT`` ceiling (no PJRT pinned-pool cap).
_HOST_DIRECT_MAX_BYTES = 1024 << 20
#: Single atomic object threshold above which callers must descend into an
#: inner contiguous axis (e.g. per-k or per-nk strips) instead of falling back
#: to monolithic or collective transfers.
_ATOMIC_OBJECT_DESCEND_BYTES = 512 << 20
#: Floor for adaptive chunk sizing when memory headroom permits.
_ADAPTIVE_CHUNK_FLOOR_BYTES = 16 << 20
#: Per-rank device transient caps for 2D ``sharded_strip`` ``all_to_all`` exchanges.
#: At P=16 (p_pres=4), 1 GiB allows full 256 MiB/rank read calls and 512 MiB
#: allows full 64 MiB/rank write calls (up to P=64, p_pres=8).
_SHARDED_STRIP_READ_TRANSIENT_CAP = 1 << 30
_SHARDED_STRIP_WRITE_TRANSIENT_CAP = 512 << 20
#: Shortest contiguous file run per rank that is written independently.  The
#: P16 bench: 1.2 MB runs 4.2 GB/s independent vs 2.6 collective; 76 kB runs
#: 0.8 vs 2.6; 12.6 kB runs 0.5 vs 4.1.
_FILE_ORDER_MIN_RUN = 1 << 20


@dataclass(frozen=True)
class AdaptiveChunkDecision:
    """Deterministic per-rank chunking decision shared across SlabIO and callers."""

    chunk_bytes: int
    descend_inner_axis: bool
    effective_cap: int
    stripe_count: int
    stripe_unit: int
    target_bytes: int
    row_bytes: int
    reason: str


def _round_up_multiple(value: int, unit: int) -> int:
    if value <= 0:
        return 0
    return ((int(value) + int(unit) - 1) // int(unit)) * int(unit)


def _round_down_multiple(value: int, unit: int) -> int:
    if value <= 0:
        return 0
    return (int(value) // int(unit)) * int(unit)


def adaptive_chunk_bytes(
    *,
    op: str = "read",
    local_bytes: int,
    row_bytes: int = 0,
    nranks: int = 1,
    stripe_count: int | None = None,
    stripe_unit: int | None = None,
    hard_cap: int | None = None,
    min_rank_room: int | None = None,
    is_1d_sharded: bool = False,
) -> AdaptiveChunkDecision:
    """Deterministic adaptive per-rank chunk-sizing policy for SlabIO and callers.

    Computes a stripe-aware per-rank chunk budget purely from replicated
    inputs (guaranteeing 100% identical plans across all ranks with zero extra
    collectives):

    * ``op="read"``: scales adaptively from 64 MiB up to **256 MiB/rank**
      (matching ``kReadRetainBudget = 256 MiB`` in ``phdf5/context.cc`` with
      zero ``cudaFreeHost`` churn and ``FFI_CPP_DIFF = 0``), proportional to
      dataset size and Lustre stripe width ``S_c * S_u``.
    * ``op="write"``: keeps the safe **64 MiB/rank** staging cap today
      (matching ``kMaxRetainedPinnedStaging = 64 MiB`` in ``phdf5/context.cc``;
      Phase B C++ raises this to 256-512 MiB x 2 ping-pong staging).
    * ``op="host_direct"``: scales up to **1 GiB/worker** when host RAM permits
      for pure-host ``O_DIRECT`` exporters (no PJRT pinned-pool cap).
    * **Never divides by ``p_pres`` on 1D shards** (which starved 64-128 x 4 MiB
      Lustre OSTs at ``P >= 16``).
    * When a single atomic row/object ``row_bytes`` exceeds the effective cap
      (e.g. ``> 512 MiB`` SOC WFN band or ``1.36 GB`` BSE eigenvector), sets
      ``descend_inner_axis=True`` so callers split an inner contiguous axis
      (``k`` / ``nk`` / sub-row) instead of falling back to collective or
      monolithic transfers.
    """
    if op not in ("read", "write", "host_direct"):
        raise ValueError(
            f"adaptive_chunk_bytes: op must be 'read', 'write', or 'host_direct'; got {op!r}")
    p = max(1, int(nranks))
    L = max(0, int(local_bytes))
    R = max(0, int(row_bytes))

    if stripe_count is None or stripe_unit is None:
        pol_c, pol_u = size_aware_stripe_policy(p, expected_bytes=L * p)
        S_c = max(1, int(pol_c if stripe_count is None else stripe_count))
        S_u = max(1 << 20, int(pol_u if stripe_unit is None else stripe_unit))
    else:
        S_c = max(1, int(stripe_count))
        S_u = max(1, int(stripe_unit))

    if hard_cap is None:
        if op == "read":
            H_cap = _FILE_ORDER_READ_MAX_BYTES
        elif op == "write":
            # Phase A safe staging cap (kMaxRetainedPinnedStaging = 64 MiB in
            # phdf5/context.cc). Phase B C++ 256-512 MiB x 2 ping-pong raises this.
            H_cap = _FILE_ORDER_WRITE_MAX_BYTES
        else:
            H_cap = _HOST_DIRECT_MAX_BYTES
    else:
        H_cap = max(1, int(hard_cap))

    if min_rank_room is not None:
        room_aligned = _round_down_multiple(max(0, int(min_rank_room)), S_u)
        floor_room = min(_ADAPTIVE_CHUNK_FLOOR_BYTES, H_cap)
        cap = min(H_cap, max(floor_room, room_aligned))
    else:
        cap = H_cap
    cap = max(1, int(cap))
    floor_bytes = min(_ADAPTIVE_CHUNK_FLOOR_BYTES, cap)

    # Target >= 2 full Lustre stripe cycles globally across P ranks, scaled by
    # dataset size while preserving >= 4 chunks for depth-1 overlap and never
    # starving below 1 full stripe cycle.  Never divided by p_pres on 1D shards.
    lustre_target = _round_up_multiple(-(-(2 * S_c * S_u) // p), S_u)
    one_cycle_rank = _round_up_multiple(-(-(S_c * S_u) // p), S_u)
    size_target = (
        (256 << 20) if L >= (2 << 30)
        else ((128 << 20) if L >= (512 << 20) else (64 << 20))
    )
    overlap_target = _round_down_multiple(L // 4, S_u) if L > 0 else 0
    target = max(lustre_target, min(size_target, max(overlap_target, one_cycle_rank)))

    # Huge single atomic object (> cap, or > 512 MiB for non-host-direct ops):
    # instruct caller to descend into an inner contiguous axis.
    descend_limit = cap if op == "host_direct" else min(cap, _ATOMIC_OBJECT_DESCEND_BYTES)
    if R > descend_limit:
        return AdaptiveChunkDecision(
            chunk_bytes=cap,
            descend_inner_axis=True,
            effective_cap=cap,
            stripe_count=S_c,
            stripe_unit=S_u,
            target_bytes=target,
            row_bytes=R,
            reason=(
                f"atomic row ({R} B) exceeds cap ({descend_limit} B): "
                "descend into inner contiguous axis"
            ),
        )

    want = max(target, _round_up_multiple(R, S_u)) if R > 0 else target
    chunk = max(floor_bytes, min(cap, want))
    tag = "adaptive_1d_unreduced" if is_1d_sharded else "adaptive_lustre_size_overlap"
    return AdaptiveChunkDecision(
        chunk_bytes=int(chunk),
        descend_inner_axis=False,
        effective_cap=cap,
        stripe_count=S_c,
        stripe_unit=S_u,
        target_bytes=target,
        row_bytes=R,
        reason=tag,
    )


def descend_inner_axis_plan(
    shape: Sequence[int],
    itemsize: int,
    budget_bytes: int,
    *,
    outer_axis: int = 0,
    min_inner_axis: int | None = None,
) -> tuple[int, int, int]:
    """Choose ``(axis, chunk_len, chunk_bytes)`` descending into inner axes.

    Used when a single outer-axis object (e.g. a ``797 MiB`` SOC WFN band or a
    ``1.36 GB`` BSE eigenvector) exceeds ``budget_bytes`` / ``512 MiB``: finds
    the first contiguous inner axis ``d >= min_inner_axis`` whose single slice
    fits ``budget_bytes`` and returns how many indices of ``d`` fit per chunk.
    """
    dims = tuple(int(s) for s in shape)
    n = len(dims)
    if n == 0:
        raise ValueError("descend_inner_axis_plan: shape must be non-empty")
    item = max(1, int(itemsize))
    budget = max(item, int(budget_bytes))
    start = int(outer_axis) + 1 if min_inner_axis is None else int(min_inner_axis)
    start = max(0, min(start, n - 1))
    for axis in range(start, n):
        extent = max(1, dims[axis])
        sub_row = item * math.prod(dims[axis + 1:])
        if sub_row <= budget:
            chunk_len = max(1, min(extent, budget // sub_row))
            return axis, chunk_len, chunk_len * sub_row
    # Even the innermost single element fits because budget >= itemsize.
    last = n - 1
    chunk_len = max(1, min(max(1, dims[last]), budget // item))
    return last, chunk_len, chunk_len * item


def _spec_axes(spec, ndim: int) -> tuple:
    """A PartitionSpec as one entry per axis: ``None`` or a tuple of mesh axes."""
    out = []
    for i in range(ndim):
        e = spec[i] if i < len(spec) else None
        out.append(None if e is None else (e,) if isinstance(e, str) else tuple(e))
    return tuple(out)


def _file_run_bytes(block, ds_shape, itemsize):
    """Longest contiguous file run of a row-major ``block`` inside ``ds_shape``."""
    run = itemsize
    for b, d in zip(reversed(block), reversed(ds_shape)):
        run *= int(b)
        if int(b) < int(d):
            break
    return run


def _file_order_plan(shape, vshape, spec, itemsize, p, mesh_axes, ds_shape,
                     budget=_FILE_ORDER_PIECE_BYTES,
                     min_run=_FILE_ORDER_MIN_RUN):
    """How one slab write leaves: ``None``, ``"as-is"`` or ``(k, rows)``.

    ``"as-is"``: the operand already is file-order row blocks -- one axis over
    all mesh axes in order, nothing else sharded -- with per-rank file runs of
    at least ``min_run``: written independently, no copy.

    ``(k, rows, lead)``: pieces of ``lead`` indices of the lead axis (the last
    axis before ``k`` with more than one valid index), one index of every other
    axis before ``k``, ``rows`` rows of axis ``k`` (a multiple of ``p``) and
    every later axis whole, each resharded to rows of ``k`` over all ranks and
    written independently.  ``k`` is the
    first axis with at least ``p`` valid rows whose row (the later axes) fits
    the per-rank ``budget``; the axes before it are indexed one at a time.
    Only unsharded axes are cut or indexed -- cutting a sharded axis would make
    XLA gather it -- so a sharded axis ``k`` is taken whole (its full carrier
    extent, clipped by the valid shape) or not at all.

    ``None``: written as it is, collectively -- one rank, a tiny slab, a sharded axis
    that would have to be cut or indexed, or pieces whose per-rank file runs
    would be shorter than ``min_run`` (independent MPI-IO loses there).
    """
    n = len(shape)
    if p == 1:
        return None                  # one rank's write is already one run
    sharded = [i for i in range(n) if spec[i] is not None]
    if len(sharded) == 1 and spec[sharded[0]] == tuple(mesh_axes):
        j = sharded[0]
        block = (1,) * j + (-(-int(shape[j]) // p),) + tuple(vshape[j + 1:])
        if _file_run_bytes(block, ds_shape, itemsize) >= min_run:
            return "as-is"
    for k in range(n):
        row = itemsize * math.prod(int(d) for d in shape[k + 1:])
        if int(vshape[k]) < p or row > budget:
            if spec[k] is not None:
                return None          # would index a sharded axis
            continue                 # index this axis, split a later one
        extent = int(shape[k]) if spec[k] is not None else int(vshape[k])
        rows_per_rank = -(-extent // p)
        if rows_per_rank * row > budget:
            if spec[k] is not None:
                return None          # would cut a sharded axis
            rows_per_rank = budget // row
        block = (1,) * k + (rows_per_rank,) + tuple(vshape[k + 1:])
        if _file_run_bytes(block, ds_shape, itemsize) < min_run:
            return None
        # Several indices of the lead axis -- the last axis before k with more
        # than one valid index -- per piece, while the piece stays within
        # budget: fewer, larger independent writes (each rank's selection is
        # then ``lead`` runs of the same length).
        lead = 1
        lead_axis = max((a for a in range(k) if int(vshape[a]) > 1), default=None)
        if lead_axis is not None:
            lead = max(1, min(int(vshape[lead_axis]),
                              budget // (rows_per_rank * row)))
        return k, rows_per_rank * p, lead
    return None


def _normalize_spec(spec, ndim: int) -> P:
    """Normalize a ``PartitionSpec`` to exact length ``ndim`` (trailing ``None`` padded)."""
    raw = tuple(spec) if spec is not None else ()
    if len(raw) < ndim:
        raw = raw + (None,) * (ndim - len(raw))
    return P(*raw[:ndim])


def _zeros_on_sharding(shape: Sequence[int], dtype, sharding: NamedSharding) -> jax.Array:
    """Allocate a zero-filled global array on ``sharding`` via per-shard tiles (0 XLA compiles)."""
    shape = tuple(int(s) for s in shape)
    np_dt = np.dtype(dtype)
    local_shape = tuple(int(s) for s in sharding.shard_shape(shape))
    buf = np.zeros(local_shape, dtype=np_dt)
    return device_put_process_tiles(shape, sharding, lambda _idx: buf)


def _piece_schedule(k, vshape, steps, rows, *, clamp_k: bool = False):
    """The ``(idx..., c0)`` loop of a file-order plan as a static mixed radix.

    Piece ``j`` of the loop (axes before ``k`` outermost, ``c0`` innermost,
    the order ``_file_order_pieces`` and ``_read_file_rows`` walk) starts at
    ``min(i_a * steps[a], vshape[a] - steps[a])`` on each axis ``a < k`` and at
    ``min(ic * rows, vshape[k] - rows)`` on axis ``k`` when ``clamp_k`` is True
    (else ``ic * rows``), where ``(i_0, ..., i_{k-1}, ic)`` are the digits of
    ``j`` in this radix.  Clamping a ragged last ``k`` piece eliminates
    duplicate tail-height XLA compiles while keeping every write/read strictly
    inside ``vshape``.
    """
    radix = tuple(-(-int(vshape[a]) // int(steps[a])) for a in range(k))
    lim = tuple(int(vshape[a]) - int(steps[a]) for a in range(k))
    lim_k = max(0, int(vshape[k]) - int(rows)) if clamp_k else int(vshape[k])
    return (int(k), radix, tuple(int(s) for s in steps), lim,
            -(-int(vshape[k]) // int(rows)), int(rows), int(lim_k), bool(clamp_k))


def _schedule_starts(j, schedule, n):
    """Slice starts of piece ``j`` (a traced int32 scalar) under ``schedule``."""
    k, radix, steps, lim, nc, rows, lim_k, clamp_k = schedule
    starts = [jnp.int32(0)] * n
    rest = j // nc
    for a in reversed(range(k)):
        starts[a] = jnp.minimum((rest % radix[a]) * steps[a], lim[a]).astype(jnp.int32)
        rest = rest // radix[a]
    raw_k = (j % nc) * rows
    starts[k] = (jnp.minimum(raw_k, lim_k) if clamp_k else raw_k).astype(jnp.int32)
    return starts


def _piece_counter(mesh):
    """Piece counter zero, cached on device without compiling a zero-input jit."""
    return device_put_process_local_cached(
        np.zeros((), dtype=np.int32), NamedSharding(mesh, P()))


@functools.lru_cache(maxsize=None)
def _file_order_take(mesh, shape, dtype, k, sizes, height, spec, schedule):
    """Slice on owned shards, then exchange bounded pieces into file rows.

    The dynamic slice must be inside the manual region: a global slice
    with a file-row output constraint can replicate the entire input before
    cutting the piece. Each explicit exchange preserves one piece per rank.
    """
    import lxkit
    n = len(shape)
    axes = tuple(mesh.axis_names)
    target = NamedSharding(mesh, P(*([None] * k), axes, *([None] * (n - k - 1))))
    source = _spec_axes(spec, n)
    local_sizes = tuple(int(sizes[d]) // math.prod(
        int(mesh.shape[a]) for a in (source[d] or ())) for d in range(n))
    present = source[k] or ()

    def take(a, j):
        # Starts from the device-resident piece counter (``_piece_schedule``).
        return piece(a, _schedule_starts(j, schedule, n)), j + 1

    def piece(a, starts):
        out = jax.lax.dynamic_slice(a, [starts[i] for i in range(n)], local_sizes)
        if height > sizes[k]:
            pad = [(0, 0)] * n
            pad[k] = (0, height - sizes[k])
            out = jnp.pad(out, pad)
        # Same volume-preserving axis order as face_to_batch_reshard, here
        # with the file split dimension and arbitrary leading axes intact.
        remaining = axes[len(present):]
        combined_src = next((d for d in range(n)
                             if d != k and source[d] == remaining
                             and len(remaining) > 1), None)
        if combined_src is not None:
            # The tuple collective uses exactly the declared linear rank
            # order on both axes. Splitting the same source dimension one
            # mesh axis at a time would permute that order. Only the owned
            # bounded piece participates, never the full resident operand.
            return lxkit.all_to_all(
                out, remaining, split_axis=k, concat_axis=combined_src,
                tiled=True)
        for ax in remaining:
            src = next((d for d in range(n) if source[d] == (ax,)), None)
            if src is not None:
                out = lxkit.all_to_all(out, ax, split_axis=k,
                                         concat_axis=src, tiled=True)
            else:
                # Replicated mesh axes already contain the same piece;
                # each rank keeps its own disjoint file-row selection.
                out = jax.lax.dynamic_slice_in_dim(
                    out, jax.lax.axis_index(ax) * (out.shape[k] // mesh.shape[ax]),
                    out.shape[k] // mesh.shape[ax], axis=k)
        return out
    rep = NamedSharding(mesh, P())
    sm = shard_map(take, mesh=mesh, in_specs=(spec, P()),
                   out_specs=(target.spec, P()), check_vma=False)
    return jax.jit(sm, in_shardings=(NamedSharding(mesh, spec), rep),
                   out_shardings=(target, rep))


def _file_order_move_supported(spec, shape, k, mesh):
    """Whether explicit row exchanges preserve this operand's global order."""
    source = _spec_axes(spec, len(shape))
    axes = tuple(mesh.axis_names)
    present = source[k] or ()
    if present != axes[:len(present)]:
        return False
    # A combined source group can move as one tuple collective only when its
    # rank order equals the target's remaining mesh order. Other combined
    # orders retain the collective hyperslab writer without a global gather.
    remaining = axes[len(present):]
    if any(len(e) != 1 and e != remaining
           for d, e in enumerate(source) if e and d != k):
        return False
    return not present or int(shape[k]) % int(mesh.size) == 0


def _resolve_adaptive_budget(
    op: str,
    shape: Sequence[int],
    source: tuple,
    itemsize: int,
    mesh: Mesh,
    *,
    stripe_layout: tuple[int, int] | None = None,
) -> tuple[int, int]:
    """Resolve ``(budget_bytes, min_run_bytes)`` via :func:`adaptive_chunk_bytes`.

    Preserves explicit test overrides of ``_file_order_plan.__defaults__``
    (e.g. ``tests/gates/phdf5_read_multi_gate.py``).
    """
    default_budget, default_min_run = _file_order_plan.__defaults__
    if (default_budget != _FILE_ORDER_PIECE_BYTES
            or default_min_run != _FILE_ORDER_MIN_RUN):
        return int(default_budget), int(default_min_run)
    p = int(mesh.size)
    sharded = [i for i, ax in enumerate(source) if ax is not None]
    is_1d = len(sharded) == 1 and source[sharded[0]] == tuple(mesh.axis_names)
    div = 1
    for ax_tuple in source:
        if ax_tuple:
            for ax in ax_tuple:
                div *= int(mesh.shape[ax])
    global_bytes = int(itemsize) * math.prod(int(d) for d in shape)
    local_bytes = global_bytes // max(1, div)
    k_ref = sharded[0] if sharded else 0
    row_bytes = int(itemsize) * math.prod(int(d) for d in shape[k_ref + 1:])
    s_c = stripe_layout[0] if stripe_layout is not None else None
    s_u = stripe_layout[1] if stripe_layout is not None else None
    decision = adaptive_chunk_bytes(
        op=op,
        local_bytes=local_bytes,
        row_bytes=row_bytes,
        nranks=p,
        stripe_count=s_c,
        stripe_unit=s_u,
        is_1d_sharded=is_1d,
    )
    return int(decision.chunk_bytes), int(default_min_run)


def _lead_as_is_steps(
    j_axis: int,
    vshape: Sequence[int],
    lead_or_steps,
) -> tuple[int, ...]:
    """Normalize ``plan[2]`` of ``("lead_as_is", j, steps)`` (or legacy scalar ``lead``)."""
    j = int(j_axis)
    if isinstance(lead_or_steps, (tuple, list)):
        steps = tuple(int(s) for s in lead_or_steps)
        if len(steps) != j:
            raise ValueError(
                f"lead_as_is steps length {len(steps)} != leading axes {j}"
            )
        return steps
    lead = int(lead_or_steps)
    lead_axis = max((a for a in range(j) if int(vshape[a]) > 1), default=None)
    return tuple(lead if a == lead_axis else 1 for a in range(j))


def _lead_as_is_plan(
    shape: Sequence[int],
    vshape: Sequence[int],
    source: tuple,
    itemsize: int,
    p: int,
    mesh_axes: tuple[str, ...],
    *,
    budget: int,
):
    """Chunk leading unsharded axes of a large 1D ``as-is`` slab with zero comm.

    Packs multiple leading axes from innermost (``j - 1``) outward toward axis
    ``0`` up to ``budget`` bytes per rank so 4D+ 1D-sharded layouts like
    ``ZStore`` ``(n_Gt, Q, b, g_tile)`` at ``P(None, None, ('x','y'), None)``
    pack ``(step_Gt, Q)`` into one bounded collective read/write (e.g.
    ``140 × 43.9 MiB -> 28 × 219.5 MiB`` at the ``256 MiB/rank`` read cap).

    Never divides ``budget`` by ``p_pres`` (1D shards have no orthogonal gather).
    Returns ``("lead_as_is", j, steps)`` when chunking is beneficial, else ``None``.
    """
    sharded = [i for i, ax in enumerate(source) if ax is not None]
    if len(sharded) != 1 or source[sharded[0]] != tuple(mesh_axes):
        return None
    j = sharded[0]
    if j == 0 or any(int(v) <= 0 for v in vshape) or not any(int(vshape[a]) > 1 for a in range(j)):
        return None
    per_single = (-(-int(shape[j]) // p)) * int(itemsize) * math.prod(
        int(d) for d in shape[j + 1:])
    local_total = per_single * math.prod(int(vshape[a]) for a in range(j))
    if local_total <= int(budget):
        return None
    steps = [1] * j
    piece_bytes = max(1, per_single)
    for a in reversed(range(j)):
        va = int(vshape[a])
        if va <= 1:
            continue
        fit = int(budget) // piece_bytes
        if fit <= 1:
            break
        step_a = min(va, fit)
        steps[a] = step_a
        piece_bytes *= step_a
        if step_a < va:
            # Partial cut on axis a: stop packing coarser axes so each piece
            # remains one clean contiguous rectangular slab over the packed suffix.
            break
    steps_t = tuple(steps)
    if all(steps_t[a] >= int(vshape[a]) for a in range(j)):
        return None
    return ("lead_as_is", j, steps_t)


def _sharded_strip_plan(
    shape: Sequence[int],
    vshape: Sequence[int],
    source: tuple,
    itemsize: int,
    mesh: Mesh,
    ds_shape: Sequence[int],
    *,
    budget: int,
    min_run: int = _FILE_ORDER_MIN_RUN,
    op: str = "write",
):
    """Generalized bounded strip plan for sharded split axes (incl. transposed layouts).

    Replaces the ``if spec[k] is not None: return None`` cliff and the
    prefix-only ``present == axes[:len(present)]`` restriction so large 2D
    faces (``P(None,'x','y')``, ``P(None,'y','x')``, ``P(None,'x',None,'y')``,
    ``P(None,'y',None)``) never drop back to multi-GB ``cudaMallocHost`` +
    2D-strided collective MPI-IO.

    Returns ``("sharded_strip", k, strip_rows, lead, file_axes)`` or ``None``.
    """
    n = len(shape)
    p = int(mesh.size)
    if p <= 1:
        return None
    mesh_axes = tuple(mesh.axis_names)
    k = next((i for i in range(n) if source[i] is not None), None)
    if k is None:
        return None
    present = source[k]
    p_pres = math.prod(int(mesh.shape[a]) for a in present)
    remaining = tuple(a for a in mesh_axes if a not in present)
    p_rem = p // max(1, p_pres)
    if p_pres <= 1 or p_rem <= 1:
        # 1D shards (p_rem == 1) are handled by "as-is" / "lead_as_is" and
        # NEVER divided by p_pres.
        return None
    # Verify remaining axes on dims > k can be exchanged cleanly without
    # permuting combined mesh-axis tuples.
    seen_rem: set[str] = set()
    for d in range(k + 1, n):
        e = source[d]
        if not e:
            continue
        if len(e) != 1 and e != remaining:
            return None
        for a in e:
            if a not in remaining or a in seen_rem:
                return None
            seen_rem.add(a)
    if int(shape[k]) % p_pres != 0:
        return None
    ml = int(shape[k]) // p_pres
    # Hard contract of _sharded_strip_take / _sharded_strip_insert and C++ shard_index.h:
    # dynamic_slice extracts ``strip_rows = p * s <= ml`` local rows before the two-stage
    # all_to_all(present) x all_to_all(remaining) splits axis k by p_pres * p_rem == p.
    # Relaxing ml < p would violate divisibility and break PHDF5 strip scatter; when ml < p,
    # return None so SlabIO falls back cleanly to the general collective/reshard path.
    if ml < p or int(vshape[k]) <= 0:
        return None
    row = int(itemsize) * math.prod(int(d) for d in shape[k + 1:])
    if row <= 0:
        return None
    transient_cap = (
        _SHARDED_STRIP_READ_TRANSIENT_CAP
        if op == "read" else _SHARDED_STRIP_WRITE_TRANSIENT_CAP
    )
    # Keep stacked all_to_all(present) transient bounded without shrinking
    # below budget when p_pres * budget <= transient_cap (e.g. P=4, P=16).
    piece_budget = min(int(budget), max(row, transient_cap // p_pres))
    if row > piece_budget:
        return None
    s = max(1, min(ml // p, piece_budget // row))
    strip_rows = p * s
    block = (1,) * k + (s,) + tuple(int(v) for v in vshape[k + 1:])
    if _file_run_bytes(block, ds_shape, itemsize) < int(min_run):
        return None
    lead = 1
    lead_axis = max((a for a in range(k) if int(vshape[a]) > 1), default=None)
    if lead_axis is not None:
        lead = max(1, min(int(vshape[lead_axis]), piece_budget // (s * row)))
    file_axes = present + remaining
    return ("sharded_strip", k, strip_rows, lead, file_axes)


def _sharded_strip_schedule(k: int, vshape: Sequence[int], steps: Sequence[int],
                            ml: int, strip_rows: int):
    """Mixed-radix schedule over leading axes ``0..k-1`` and local axis-``k`` strip."""
    radix = tuple(-(-int(vshape[a]) // int(steps[a])) for a in range(k))
    lim = tuple(int(vshape[a]) - int(steps[a]) for a in range(k))
    nc = -(-int(ml) // int(strip_rows))
    lim_k = max(0, int(ml) - int(strip_rows))
    return (int(k), radix, tuple(int(s) for s in steps), lim,
            int(nc), int(strip_rows), int(lim_k), True)


@functools.lru_cache(maxsize=None)
def _lead_as_is_take(mesh, shape, dtype, j_axis, steps, spec, schedule):
    """Slice leading unsharded axes of a 1D ``as-is`` array inside ``shard_map`` (0 comm)."""
    n = len(shape)
    source = _spec_axes(spec, n)
    local_sizes = tuple(
        int(steps[d]) if d < j_axis
        else int(shape[d]) // math.prod(int(mesh.shape[a]) for a in (source[d] or ()))
        for d in range(n)
    )
    out_sharding = NamedSharding(mesh, spec)
    rep = NamedSharding(mesh, P())

    def take(a, counter):
        starts = _schedule_starts(counter, schedule, n)
        starts[j_axis] = jnp.int32(0)
        return jax.lax.dynamic_slice(a, [starts[d] for d in range(n)], local_sizes), counter + 1

    sm = shard_map(take, mesh=mesh, in_specs=(spec, P()),
                   out_specs=(spec, P()), check_vma=False)
    return jax.jit(sm, in_shardings=(NamedSharding(mesh, spec), rep),
                   out_shardings=(out_sharding, rep))


@functools.lru_cache(maxsize=None)
def _lead_as_is_insert(mesh, shape, dtype, j_axis, spec, schedule):
    """Insert one leading-axis slice of a 1D ``as-is`` read into donated ``dst`` (0 comm)."""
    n = len(shape)
    sh = NamedSharding(mesh, spec)
    rep = NamedSharding(mesh, P())

    def insert(dst, piece, counter):
        starts = _schedule_starts(counter, schedule, n)
        starts[j_axis] = jnp.int32(0)
        return jax.lax.dynamic_update_slice(dst, piece, [starts[d] for d in range(n)]), counter + 1

    sm = shard_map(insert, mesh=mesh, in_specs=(spec, spec, P()),
                   out_specs=(spec, P()), check_vma=False)
    return jax.jit(sm, donate_argnums=(0,),
                   in_shardings=(sh, sh, rep), out_shardings=(sh, rep))


@functools.lru_cache(maxsize=None)
def _sharded_strip_take(mesh, shape, dtype, k, steps, strip_rows, spec, file_axes, schedule):
    """Extract one local strip of ``A`` and exchange into ``p_pres`` file-order pieces.

    Ordering proof: ``all_to_all(present)`` splits ``strip_rows`` outermost
    before ``remaining`` splits innermost, so each returned piece ``src_p``
    has exact linear rank order ``file_axes = present + remaining`` matching
    native C++ ``shard_index.h`` with 1.00x inter-node volume.
    """
    import lxkit
    n = len(shape)
    source = _spec_axes(spec, n)
    present = source[k]
    p_pres = math.prod(int(mesh.shape[a]) for a in present)
    remaining = tuple(a for a in file_axes if a not in present)
    local_a = tuple(
        int(shape[d]) // math.prod(int(mesh.shape[a]) for a in (source[d] or ()))
        for d in range(n)
    )
    local_sizes = tuple(int(s) for s in steps) + (int(strip_rows),) + local_a[k + 1:]
    file_spec = P(*([None] * k), file_axes, *([None] * (n - k - 1)))
    file_sharding = NamedSharding(mesh, file_spec)
    rep = NamedSharding(mesh, P())

    def take(a, counter):
        starts = _schedule_starts(counter, schedule, n)
        t = jax.lax.dynamic_slice(a, [starts[d] for d in range(n)], local_sizes)
        # Prepend slot axis 0 of size 1 -> all_to_all(present) fills p_pres slots.
        t = t[None, ...]
        t = lxkit.all_to_all(t, present, split_axis=k + 1, concat_axis=0, tiled=True)
        combined_src = next(
            (d for d in range(k + 1, n)
             if source[d] == remaining and len(remaining) > 1),
            None,
        )
        if combined_src is not None:
            t = lxkit.all_to_all(
                t, remaining, split_axis=k + 1,
                concat_axis=combined_src + 1, tiled=True)
        else:
            for ax in remaining:
                src = next((d for d in range(k + 1, n) if source[d] == (ax,)), None)
                if src is not None:
                    t = lxkit.all_to_all(
                        t, ax, split_axis=k + 1, concat_axis=src + 1, tiled=True)
                else:
                    sz = int(mesh.shape[ax])
                    chunk_k = t.shape[k + 1] // sz
                    t = jax.lax.dynamic_slice_in_dim(
                        t, jax.lax.axis_index(ax) * chunk_k, chunk_k, axis=k + 1)
        return tuple(t[src_p] for src_p in range(p_pres)), counter + 1

    sm = shard_map(
        take, mesh=mesh, in_specs=(spec, P()),
        out_specs=(tuple(file_spec for _ in range(p_pres)), P()),
        check_vma=False,
    )
    return jax.jit(
        sm,
        in_shardings=(NamedSharding(mesh, spec), rep),
        out_shardings=(tuple(file_sharding for _ in range(p_pres)), rep),
    )


@functools.lru_cache(maxsize=None)
def _sharded_strip_insert(mesh, shape, dtype, spec, k, steps, strip_rows,
                          compact_tail, file_axes, schedule):
    """Exact inverse of :func:`_sharded_strip_take`: scatter ``p_pres`` strips into ``dst``."""
    import lxkit
    n = len(shape)
    source = _spec_axes(spec, n)
    present = source[k]
    p_pres = math.prod(int(mesh.shape[a]) for a in present)
    remaining = tuple(a for a in file_axes if a not in present)
    file_spec = P(*([None] * k), file_axes, *([None] * (n - k - 1)))
    file_sharding = NamedSharding(mesh, file_spec)
    dst_sharding = NamedSharding(mesh, spec)
    rep = NamedSharding(mesh, P())
    pad_tail = tuple(int(shape[d]) - int(compact_tail[d - k - 1]) for d in range(k + 1, n))
    need_pad = any(pv > 0 for pv in pad_tail)

    def insert(dst, pieces, counter):
        starts = _schedule_starts(counter, schedule, n)
        t = jnp.stack(pieces, axis=0)
        if need_pad:
            pad = [(0, 0)] * (k + 2) + [(0, pv) for pv in pad_tail]
            t = jnp.pad(t, pad)
        combined_src = next(
            (d for d in range(k + 1, n)
             if source[d] == remaining and len(remaining) > 1),
            None,
        )
        if combined_src is not None:
            t = lxkit.all_to_all(
                t, remaining, split_axis=combined_src + 1,
                concat_axis=k + 1, tiled=True)
        else:
            for ax in reversed(remaining):
                src = next((d for d in range(k + 1, n) if source[d] == (ax,)), None)
                if src is not None:
                    t = lxkit.all_to_all(
                        t, ax, split_axis=src + 1, concat_axis=k + 1, tiled=True)
                else:
                    t = jax.lax.all_gather(t, ax, axis=k + 1, tiled=True)
        t = lxkit.all_to_all(t, present, split_axis=0, concat_axis=k + 1, tiled=True)
        t = t[0]
        return jax.lax.dynamic_update_slice(dst, t, [starts[d] for d in range(n)]), counter + 1

    sm = shard_map(
        insert, mesh=mesh,
        in_specs=(spec, tuple(file_spec for _ in range(p_pres)), P()),
        out_specs=(spec, P()),
        check_vma=False,
    )
    return jax.jit(
        sm,
        donate_argnums=(0,),
        in_shardings=(dst_sharding, tuple(file_sharding for _ in range(p_pres)), rep),
        out_shardings=(dst_sharding, rep),
    )


def _sharded_strip_pieces(A, off, vshape, plan, mesh):
    """Yield ``(piece, offset, valid_shape)`` for a ``("sharded_strip", ...)`` plan."""
    _, k, strip_rows, lead, file_axes = plan
    shape = tuple(int(d) for d in A.shape)
    source = _spec_axes(A.sharding.spec, A.ndim)
    present = source[k]
    p_pres = math.prod(int(mesh.shape[a]) for a in present)
    ml = shape[k] // p_pres
    lead_axis = max((a for a in range(k) if int(vshape[a]) > 1), default=None)
    steps = tuple(lead if a == lead_axis else 1 for a in range(k))
    schedule = _sharded_strip_schedule(k, vshape, steps, ml, strip_rows)
    take = _sharded_strip_take(
        mesh, shape, A.dtype, k, steps, strip_rows,
        A.sharding.spec, file_axes, schedule,
    )
    j = _piece_counter(mesh)
    for idx in itertools.product(*(range(0, int(vshape[a]), steps[a]) for a in range(k))):
        idx_eff = tuple(min(i, int(vshape[a]) - steps[a]) for a, i in enumerate(idx))
        for l0 in range(0, ml, strip_rows):
            l0_eff = min(l0, ml - strip_rows)
            pieces, j = take(A, j)
            for src_p, piece in enumerate(pieces):
                g0 = src_p * ml + l0_eff
                valid_k = max(0, min(strip_rows, int(vshape[k]) - g0))
                if valid_k <= 0:
                    continue
                p_off = (
                    tuple(int(off[a]) + idx_eff[a] for a in range(k))
                    + (int(off[k]) + g0,)
                    + tuple(int(o) for o in off[k + 1:])
                )
                p_valid = tuple(steps) + (valid_k,) + tuple(int(v) for v in vshape[k + 1:])
                yield piece, p_off, p_valid


def _lead_as_is_pieces(A, off, vshape, plan, mesh):
    """Yield ``(piece, offset, valid_shape)`` for a ``("lead_as_is", j, steps)`` plan."""
    _, j_axis, lead_or_steps = plan
    shape = tuple(int(d) for d in A.shape)
    steps = _lead_as_is_steps(j_axis, vshape, lead_or_steps)
    schedule = _piece_schedule(j_axis, vshape, steps, int(shape[j_axis]), clamp_k=False)
    take = _lead_as_is_take(
        mesh, shape, A.dtype, j_axis, steps, A.sharding.spec, schedule,
    )
    counter = _piece_counter(mesh)
    for idx in itertools.product(*(range(0, int(vshape[a]), steps[a]) for a in range(j_axis))):
        idx_eff = tuple(min(i, int(vshape[a]) - steps[a]) for a, i in enumerate(idx))
        piece, counter = take(A, counter)
        p_off = (
            tuple(int(off[a]) + idx_eff[a] for a in range(j_axis))
            + tuple(int(o) for o in off[j_axis:])
        )
        p_valid = tuple(steps) + tuple(int(v) for v in vshape[j_axis:])
        yield piece, p_off, p_valid


def _write_route(shape, vshape, spec, itemsize, mesh, ds_shape, *, stripe_layout=None):
    """How ``write_slab`` sends one operand: ``None``, ``"as-is"``, or a piece/strip plan.

    Uses :func:`adaptive_chunk_bytes` (Phase A write cap ``64 MiB/rank`` matching
    ``kMaxRetainedPinnedStaging``; never divided by ``p_pres`` on 1D shards) and
    extends :func:`_file_order_plan` with ``"lead_as_is"`` and ``"sharded_strip"``
    so large sharded faces never drop to multi-GB collective staging.
    ``write_slab`` dispatches on it and ``write_device_scratch`` prices it, so
    the two cannot disagree.
    """
    shape = tuple(int(d) for d in shape)
    vshape_t = tuple(int(v) for v in vshape)
    ds_t = tuple(int(d) for d in ds_shape)
    source = _spec_axes(spec, len(shape))
    budget, min_run = _resolve_adaptive_budget(
        "write", shape, source, int(itemsize), mesh, stripe_layout=stripe_layout)
    plan = _file_order_plan(shape, vshape_t, source, int(itemsize),
                            int(mesh.size), tuple(mesh.axis_names), ds_t,
                            budget=budget, min_run=min_run)
    if plan == "as-is":
        lead_plan = _lead_as_is_plan(
            shape, vshape_t, source, int(itemsize), int(mesh.size),
            tuple(mesh.axis_names), budget=budget)
        return lead_plan if lead_plan is not None else "as-is"
    if plan is not None and _file_order_move_supported(spec, shape, plan[0], mesh):
        return plan
    return _sharded_strip_plan(
        shape, vshape_t, source, int(itemsize), mesh, ds_t,
        budget=budget, min_run=min_run, op="write")


def _file_order_piece_bytes(value, vshape, plan, mesh, write_bytes):
    """Per-rank new bytes of a ``(k, rows, lead)`` write, compiled and never run.

    The exchange programs are the ones :func:`_file_order_pieces` runs (one per
    distinct piece height), lowered at ``value``'s abstract shape and
    sharding; each is priced with its file-row output plus
    ``write_bytes(piece)``, the write call that consumes it.  The pieces the
    lane holds afterwards are the caller's (``retained_previous_write_inputs``).
    """
    from runtime.aot_memory import compiled_new_bytes
    k, rows, lead = plan
    n, p = len(value.shape), int(mesh.size)
    shape = tuple(int(d) for d in value.shape)
    spec = value.sharding.spec
    whole = _spec_axes(spec, n)[k] is not None
    clamp_k = (not whole) and int(vshape[k]) >= int(rows)
    lead_axis = max((a for a in range(k) if int(vshape[a]) > 1), default=None)
    steps = tuple(lead if a == lead_axis else 1 for a in range(k))
    schedule = _piece_schedule(k, vshape, steps, rows, clamp_k=clamp_k)
    counter = jax.ShapeDtypeStruct((), jnp.int32, sharding=NamedSharding(mesh, P()))
    rows_spec = NamedSharding(mesh, P(*([None] * k), tuple(mesh.axis_names),
                                      *([None] * (n - k - 1))))
    peak = 0
    for take_k in sorted({shape[k] if whole else (
            rows if clamp_k else min(rows, int(vshape[k]) - c0))
            for c0 in range(0, int(vshape[k]), rows)}):
        height = -(-take_k // p) * p
        sizes = steps + (take_k,) + shape[k + 1:]
        take = _file_order_take(mesh, shape, value.dtype, k, sizes, height, spec, schedule)
        piece = jax.ShapeDtypeStruct(steps + (height,) + shape[k + 1:], value.dtype,
                                     sharding=rows_spec)
        peak = max(peak, compiled_new_bytes(take.lower(value, counter).compile())
                   + int(write_bytes(piece)))
    return peak


def _file_order_pieces(A, off, vshape, plan, mesh):
    """Yield ``(piece, offset, valid_shape)`` for a ``(k, rows, lead)`` plan."""
    k, rows, lead = plan
    p = int(mesh.size)
    whole = _spec_axes(A.sharding.spec, A.ndim)[k] is not None
    clamp_k = (not whole) and int(vshape[k]) >= int(rows)
    lead_axis = max((a for a in range(k) if int(vshape[a]) > 1), default=None)
    steps = [lead if a == lead_axis else 1 for a in range(k)]
    schedule = _piece_schedule(k, vshape, steps, rows, clamp_k=clamp_k)
    j = _piece_counter(mesh)
    for idx in itertools.product(*(range(0, int(vshape[a]), steps[a]) for a in range(k))):
        # A short last lead block starts earlier, so every piece has one
        # compiled shape and stays inside the valid extent; the rows it
        # re-covers get the bytes an earlier piece already wrote.
        idx = tuple(min(i, int(vshape[a]) - steps[a]) for a, i in enumerate(idx))
        for c0 in range(0, int(vshape[k]), rows):
            if clamp_k:
                c0_eff = min(c0, int(vshape[k]) - rows)
                real = rows
            else:
                c0_eff = c0
                real = min(rows, int(vshape[k]) - c0)
            take_k = int(A.shape[k]) if whole else real
            sizes = tuple(steps) + (take_k,) + tuple(int(d) for d in A.shape[k + 1:])
            take = _file_order_take(mesh, tuple(int(d) for d in A.shape), A.dtype, k,
                                    sizes, -(-take_k // p) * p, A.sharding.spec,
                                    schedule)
            p_off = (tuple(int(off[a]) + idx[a] for a in range(k))
                     + (int(off[k]) + c0_eff,) + tuple(int(o) for o in off[k + 1:]))
            p_valid = tuple(steps) + (real,) + tuple(int(v) for v in vshape[k + 1:])
            piece, j = take(A, j)
            yield piece, p_off, p_valid



def _file_order_read_plan(shape, vshape, spec, itemsize, mesh, ds_shape,
                          *, stripe_layout=None):
    """Bounded file rows for distributed payloads using adaptive read sizing (64->256 MiB/rank).

    Uses :func:`adaptive_chunk_bytes` (scaling up to ``256 MiB/rank`` matching
    ``kReadRetainBudget = 256 MiB`` in ``phdf5/context.cc``, never dividing by
    ``p_pres`` on 1D shards).  Handles standard prefix file-order pieces,
    leading-axis 1D ``lead_as_is`` chunking, and generalized ``sharded_strip``
    (including transposed ``P(None,'y','x')`` and partially-replicated
    ``P(None,'y',None)`` layouts).
    """
    axes = tuple(mesh.axis_names)
    shape_t = tuple(int(d) for d in shape)
    vshape_t = tuple(int(v) for v in vshape)
    ds_t = tuple(int(d) for d in ds_shape)
    source = _spec_axes(spec, len(shape_t))
    budget, min_run = _resolve_adaptive_budget(
        "read", shape_t, source, int(itemsize), mesh, stripe_layout=stripe_layout)
    plan = _file_order_plan(shape_t, vshape_t, source, int(itemsize),
                            int(mesh.size), axes, ds_t,
                            budget=budget, min_run=min_run)
    if plan == "as-is":
        return _lead_as_is_plan(
            shape_t, vshape_t, source, int(itemsize), int(mesh.size),
            axes, budget=budget)
    if plan is not None:
        k = plan[0]
        present = source[k] or ()
        remaining = axes[len(present):]
        used = tuple(a for e in source[k + 1:] if e for a in e)
        if (not any(source[:k]) and remaining and len(used) == len(remaining)
                and set(used) == set(remaining)
                and _file_order_move_supported(spec, shape_t, k, mesh)):
            return plan
    return _sharded_strip_plan(
        shape_t, vshape_t, source, int(itemsize), mesh, ds_t,
        budget=budget, min_run=min_run, op="read")


@functools.lru_cache(maxsize=None)
def _file_order_read_insert(mesh, shape, dtype, spec, k, compact_shape,
                            carrier_shape, real_rows, schedule):
    """Pad one compact file piece, inverse-exchange it and donate its owner.

    Staging scales as one bounded piece/P, independent of total k rows and
    matrix extent. The resident output is global_bytes/P. Both CPU and GPU
    use the existing FFI read and the same native XLA collectives.
    """
    import lxkit
    n = len(shape)
    axes = tuple(mesh.axis_names)
    source = _spec_axes(spec, n)
    present = source[k] or ()
    remaining = axes[len(present):]
    file_spec = P(*([None] * k), axes, *([None] * (n - k - 1)))

    def insert(dst, piece, j):
        starts = _schedule_starts(j, schedule, n)    # device-resident counter
        pad = [(0, int(carrier_shape[d]) - int(compact_shape[d]))
               for d in range(n)]
        piece = jnp.pad(piece, pad)
        combined = next((d for d in range(k + 1, n)
                         if source[d] == remaining and len(remaining) > 1), None)
        if combined is not None:
            piece = lxkit.all_to_all(piece, remaining, split_axis=combined,
                                      concat_axis=k, tiled=True)
        else:
            for ax in reversed(remaining):
                d = next(d for d in range(k + 1, n) if source[d] == (ax,))
                piece = lxkit.all_to_all(piece, ax, split_axis=d,
                                          concat_axis=k, tiled=True)
        if not present:
            piece = jax.lax.slice_in_dim(piece, 0, real_rows, axis=k)
        return jax.lax.dynamic_update_slice(dst, piece,
                                            [starts[d] for d in range(n)]), j + 1

    sm = shard_map(insert, mesh=mesh, in_specs=(spec, file_spec, P()),
                   out_specs=(spec, P()), check_vma=False)
    return jax.jit(sm, donate_argnums=(0,),
                   in_shardings=(NamedSharding(mesh, spec),
                                 NamedSharding(mesh, file_spec),
                                 NamedSharding(mesh, P())),
                   out_shardings=(NamedSharding(mesh, spec), NamedSharding(mesh, P())))


def _normalize_slab_request(
    *,
    op: str,
    name: str,
    offset: Sequence[int] | None,
    slab_shape: Sequence[int],
    global_shape: Sequence[int] | None,
    check_bounds: bool = True,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Return ``(offset, slab_shape, global_shape)`` after basic checks."""
    shape = tuple(int(s) for s in slab_shape)
    if not shape:
        raise ValueError(f"{op} {name!r}: slab shape must be non-empty")
    if any(s < 0 for s in shape):
        raise ValueError(f"{op} {name!r}: negative slab shape {shape}")

    off = tuple(int(o) for o in (offset if offset is not None
                                else (0,) * len(shape)))
    gshape = tuple(int(s) for s in (global_shape if global_shape is not None
                                   else shape))

    if len(off) != len(shape) or len(gshape) != len(shape):
        raise ValueError(
            f"{op} {name!r}: rank mismatch offset={off}, "
            f"slab_shape={shape}, global_shape={gshape}")
    if any(o < 0 for o in off):
        raise ValueError(f"{op} {name!r}: negative offset {off}")
    if any(g < 0 for g in gshape):
        raise ValueError(f"{op} {name!r}: negative global shape {gshape}")

    if check_bounds:
        over = [
            (i, off[i], shape[i], gshape[i])
            for i in range(len(shape))
            if off[i] + shape[i] > gshape[i]
        ]
        if over:
            details = ", ".join(
                f"dim {i}: {o}+{s}>{g}" for i, o, s, g in over)
            raise ValueError(
                f"{op} {name!r}: slab exceeds global shape ({details})")
    return off, shape, gshape


def _derive_valid_shape(
    slab_shape: Sequence[int],
    offset: Sequence[int],
    ds_shape: Sequence[int],
) -> tuple[int, ...]:
    """``min(slab, dataset - offset)`` per dim, floored at 0."""
    return tuple(max(0, min(int(s), int(g) - int(o)))
                 for s, o, g in zip(slab_shape, offset, ds_shape))


def _normalize_valid_shape(
    *,
    op: str,
    name: str,
    valid_shape: Sequence[int] | None,
    slab_shape: Sequence[int],
    offset: Sequence[int],
    ds_shape: Sequence[int] | None = None,
) -> tuple[int, ...]:
    """Return the logical on-file extent inside a possibly padded slab."""
    shape = tuple(int(s) for s in slab_shape)
    off = tuple(int(o) for o in offset)
    gshape = None if ds_shape is None else tuple(int(s) for s in ds_shape)

    if valid_shape is None:
        if gshape is None:
            return shape
        if len(gshape) != len(shape):
            raise ValueError(
                f"{op} {name!r}: dataset rank {len(gshape)} does not match "
                f"slab rank {len(shape)} (dataset={gshape}, slab={shape})")
        return _derive_valid_shape(shape, off, gshape)

    vshape = tuple(int(s) for s in valid_shape)
    if len(vshape) != len(shape):
        raise ValueError(
            f"{op} {name!r}: valid_shape rank mismatch "
            f"valid_shape={vshape}, slab_shape={shape}")
    if any(s < 0 for s in vshape):
        raise ValueError(f"{op} {name!r}: negative valid_shape {vshape}")
    too_large = [
        (i, vshape[i], shape[i])
        for i in range(len(shape))
        if vshape[i] > shape[i]
    ]
    if too_large:
        details = ", ".join(f"dim {i}: {v}>{s}"
                            for i, v, s in too_large)
        raise ValueError(
            f"{op} {name!r}: valid_shape exceeds slab shape ({details})")
    if gshape is not None:
        over = [
            (i, off[i], vshape[i], gshape[i])
            for i in range(len(shape))
            if off[i] + vshape[i] > gshape[i]
        ]
        if over:
            details = ", ".join(
                f"dim {i}: {o}+{s}>{g}" for i, o, s, g in over)
            raise ValueError(
                f"{op} {name!r}: valid slab exceeds dataset extent "
                f"({details}).  valid_shape is an explicit override; drop it "
                f"and SlabIO clips the slab to the dataset instead.")
    return vshape


def _normalize_window_tables(
    *, name: str, offsets, valid_shapes, ndim: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate and return ``(offsets, valid_shapes)`` as ``(n, ndim)`` int64."""
    off = np.asarray(offsets, dtype=np.int64)
    val = np.asarray(valid_shapes, dtype=np.int64)
    for what, tbl in (("offsets", off), ("valid_shapes", val)):
        if tbl.ndim != 2:
            raise ValueError(
                f"read_slabs {name!r}: {what} must be a 2-D (n_windows, "
                f"ndim) table; got shape {tuple(tbl.shape)}")
    if off.shape[0] != val.shape[0]:
        raise ValueError(
            f"read_slabs {name!r}: offsets and valid_shapes describe "
            f"different window counts ({off.shape[0]} vs {val.shape[0]}); "
            f"they are two columns of ONE table of windows.")
    if off.shape[0] == 0:
        raise ValueError(f"read_slabs {name!r}: at least one window is required")
    if off.shape[1] != ndim or val.shape[1] != ndim:
        raise ValueError(
            f"read_slabs {name!r}: window tables have ndim "
            f"{off.shape[1]}/{val.shape[1]} but the slab shape has {ndim} "
            f"dimensions; every window is a slab of that one shape, so all "
            f"three ranks must agree.")
    if (off < 0).any() or (val < 0).any():
        raise ValueError(
            f"read_slabs {name!r}: negative entry in the window tables "
            f"(offsets min {int(off.min())}, valid_shapes min "
            f"{int(val.min())})")
    return off, val


def _validate_disjoint_ascending_windows(
    *,
    name: str,
    offsets: np.ndarray,
    valid_shapes: np.ndarray,
    window_axis: int,
) -> None:
    """Validate that non-empty ``read_slabs`` windows are pairwise disjoint and ascending in file order.

    HDF5 ``H5S_SELECT_OR`` enumerates selected file elements in row-major
    coordinate order and maps them linearly onto ``memspace`` (which inserts
    the window index at ``window_axis``).  Overlapping windows cause
    ``npts_file != npts_mem`` failures, and out-of-order or interleaving
    windows would silently permute window payloads.
    """
    n_win, ndim = int(offsets.shape[0]), int(offsets.shape[1])
    ax = int(window_axis)
    if ax < 0 or ax > ndim:
        raise ValueError(
            f"read_slabs {name!r}: window_axis={ax} out of range [0, {ndim}]"
        )
    if n_win <= 1:
        return
    prev_w: int | None = None
    prev_o: np.ndarray | None = None
    prev_v: np.ndarray | None = None
    for w in range(n_win):
        v = valid_shapes[w]
        if (v == 0).any():
            continue
        o = offsets[w]
        if prev_o is not None and prev_v is not None:
            same_prefix = (ax == 0) or bool(np.array_equal(prev_o[:ax], o[:ax]))
            if same_prefix:
                if ax == ndim:
                    raise ValueError(
                        f"read_slabs {name!r}: windows {prev_w} and {w} overlap "
                        f"with identical offsets {tuple(int(x) for x in o)} at window_axis={ax}"
                    )
                prev_hi = tuple(int(prev_o[d] + prev_v[d] - 1) for d in range(ax, ndim))
                curr_lo = tuple(int(o[d]) for d in range(ax, ndim))
                if not (prev_hi < curr_lo):
                    raise ValueError(
                        f"read_slabs {name!r}: windows {prev_w} "
                        f"(offset={tuple(int(x) for x in prev_o)}, "
                        f"valid={tuple(int(x) for x in prev_v)}) and {w} "
                        f"(offset={tuple(int(x) for x in o)}, "
                        f"valid={tuple(int(x) for x in v)}) are overlapping or "
                        f"not strictly ascending in file order along axes >= {ax}"
                    )
            else:
                if not (bool((prev_v[:ax] == 1).all()) and bool((v[:ax] == 1).all())):
                    raise ValueError(
                        f"read_slabs {name!r}: windows {prev_w} and {w} have differing "
                        f"prefix offsets {tuple(int(x) for x in prev_o[:ax])} vs "
                        f"{tuple(int(x) for x in o[:ax])} with prefix extents > 1 "
                        f"before window_axis={ax}"
                    )
                prev_hi = tuple(int(prev_o[d] + prev_v[d] - 1) for d in range(ndim))
                curr_lo = tuple(int(o[d]) for d in range(ndim))
                if not (prev_hi < curr_lo):
                    raise ValueError(
                        f"read_slabs {name!r}: windows {prev_w} and {w} are overlapping "
                        f"or not strictly ascending in file order"
                    )
        prev_w, prev_o, prev_v = w, o, v


def _rank_block_offset(
    *,
    rank: int,
    per_rank_shape: Sequence[int],
    axis_count_per_dim: Sequence[int],
    axis_flat: Sequence[int],
    mesh_shape: Sequence[int],
) -> np.ndarray:
    """``(ndim,)`` — where one rank's block starts INSIDE a window.

    Transcribes the handler's own arithmetic (``read_ffi.cc``, "per-rank
    coord shift on sharded dims"): un-ravel the rank through ``mesh_shape``
    row-major, then for a dim sharded by several mesh axes combine their
    coordinates leftmost-is-slowest — JAX's order, which is what
    ``axis_flat`` records.  A replicated dim contributes 0, so every rank
    starts that dim at the window origin.

    Posted read controls contain only this process's counts. Computing all
    ranks' offsets would add O(world) Python work to every union read.
    """
    ndim = len(tuple(per_rank_shape))
    dims = tuple(int(m) for m in mesh_shape)
    out = np.zeros((ndim,), dtype=np.int64)
    coord = np.unravel_index(int(rank), dims)
    flat = 0
    for d in range(ndim):
        na = int(axis_count_per_dim[d])
        block, stride = 0, 1
        for k in range(na - 1, -1, -1):
            ax = int(axis_flat[flat + k])
            block += int(coord[ax]) * stride
            stride *= dims[ax]
        flat += na
        out[d] = block * int(per_rank_shape[d])
    return out


def _derive_window_counts(
    *,
    per_rank_shape: Sequence[int],
    rank_offsets: np.ndarray,
    valid_shapes: np.ndarray,
) -> np.ndarray:
    """``(world * n_windows, ndim)`` per-rank hyperslab counts.

    One :func:`_derive_valid_shape` per (rank, window): the rank's block
    shape, clipped to what is left of that window's VALID extent past the
    rank's own offset into it.  A rank whose block starts past the valid
    extent on a dim gets 0 there — it selects nothing, and the handler's
    pre-zeroed staging buffer makes its tile read as exactly zero, which is
    the pad-row semantics the one-rectangle read has everywhere else.
    Equivalently ``sum_r count[r, w, d] == valid_shapes[w][d]`` on a dim
    the world shards, which is the invariant the regression cells assert.

    Row layout is rank-major, window-minor. The posted-control caller passes
    only this rank's offset, producing its ``(n_windows, ndim)`` control
    without constructing or sending another rank's rows.
    """
    world = int(rank_offsets.shape[0])
    n_win = int(valid_shapes.shape[0])
    ndim = len(tuple(per_rank_shape))
    counts = np.zeros((world, n_win, ndim), dtype=np.int64)
    for r in range(world):
        for w in range(n_win):
            counts[r, w] = _derive_valid_shape(
                per_rank_shape, rank_offsets[r], valid_shapes[w])
    return counts.reshape(world * n_win, ndim)


# ---------------------------------------------------------------------------
# Dataset geometry and shared request normalization (shared by FFI & serial)
# ---------------------------------------------------------------------------
class _DatasetGeometry:
    """Per-handle record of dataset logical geometry and shared request validation."""

    def _geom_init(self) -> None:
        self._ds_geom: dict[str, tuple[tuple[int, ...], "np.dtype"]] = {}

    def _remember_geom(self, name: str, shape, dtype) -> None:
        self._ds_geom[str(name)] = (
            tuple(int(s) for s in shape), np.dtype(dtype))

    def _known_shape(self, name: str) -> tuple[int, ...] | None:
        got = self._ds_geom.get(str(name))
        return None if got is None else got[0]

    def _drain_for_read(self) -> None:
        """Hook overridden by async backends before any read or geometry query."""

    def write_attr(self, name: str, value) -> None:
        """Queue a small replicated dataset for rank-0 publication at close()."""
        self._deferred_attrs.append((name, _snapshot_deferred_value(value)))

    def padded_shape_for(self, name: str, *, mesh: Mesh, partition_spec: P
                         ) -> tuple[int, ...]:
        """Return dataset shape rounded UP to be shardable by ``partition_spec``."""
        self._drain_for_read()
        ds_shape, _ = self._dataset_geom(name)
        return mesh_divisible_shape(ds_shape, mesh, partition_spec)

    def _resolve_write_geometry(
        self,
        name: str,
        *,
        slab_shape: Sequence[int],
        offset: Sequence[int] | None,
        global_shape: Sequence[int] | None,
        valid_shape: Sequence[int] | None,
        create_fn,
        sharding: NamedSharding | None = None,
    ):
        """Normalize a write_slab request, validate block divisibility, auto-create if new."""
        off, shape, req_gshape = _normalize_slab_request(
            op="write_slab", name=name, offset=offset,
            slab_shape=slab_shape, global_shape=global_shape,
            check_bounds=False)
        mesh_shape = tuple(int(self.mesh.shape[ax]) for ax in self.mesh.axis_names)
        if sharding is not None:
            axis_count_per_dim, axis_flat = _sharding_to_axis_info(
                sharding, len(shape))
            _validate_block_divisible(
                op="write_slab", name=name, shape=shape,
                axis_count_per_dim=axis_count_per_dim,
                axis_flat=axis_flat, mesh_shape=mesh_shape)
        ds_shape = self._known_shape(name)
        if ds_shape is None:
            ds_shape = req_gshape
            create_fn(ds_shape)
        elif global_shape is not None and req_gshape != ds_shape:
            raise ValueError(
                f"write_slab {name!r}: global_shape={req_gshape} contradicts "
                f"the dataset's extent {ds_shape}.  global_shape is only "
                f"needed to CREATE a dataset; drop it and SlabIO uses the "
                f"dataset's own shape.")
        vshape = _normalize_valid_shape(
            op="write_slab", name=name, valid_shape=valid_shape,
            slab_shape=shape, offset=off, ds_shape=ds_shape)
        return off, shape, ds_shape, vshape, mesh_shape

    def _prepare_read_slab(
        self,
        name: str,
        *,
        shape: Sequence[int] | None,
        dtype,
        offset: Sequence[int] | None,
        valid_shape: Sequence[int] | None,
        mesh: Mesh,
        partition_spec: P | None,
        op: str = "read_slab",
    ):
        """Validate a single-slab read request against dataset geometry and mesh sharding."""
        ds_shape, ds_dtype = self._dataset_geom(name)
        if shape is None:
            shape = ds_shape
        if dtype is None:
            dtype = ds_dtype
        off, read_shape, _ = _normalize_slab_request(
            op=op, name=name, offset=offset,
            slab_shape=shape, global_shape=None, check_bounds=False)
        if partition_spec is None:
            partition_spec = P(*([None] * len(read_shape)))
        sharding = NamedSharding(mesh, partition_spec)
        axis_count_per_dim, axis_flat = _sharding_to_axis_info(
            sharding, len(read_shape))
        mesh_shape = tuple(int(mesh.shape[ax]) for ax in mesh.axis_names)
        vshape = _normalize_valid_shape(
            op=op, name=name, valid_shape=valid_shape,
            slab_shape=read_shape, offset=off, ds_shape=ds_shape)
        _validate_block_divisible(
            op=op, name=name, shape=read_shape,
            axis_count_per_dim=axis_count_per_dim,
            axis_flat=axis_flat, mesh_shape=mesh_shape)
        return (ds_shape, dtype, off, read_shape, vshape, partition_spec,
                sharding, axis_count_per_dim, axis_flat, mesh_shape)

    def _prepare_read_slabs(
        self,
        name: str,
        *,
        shape: Sequence[int],
        offsets,
        valid_shapes,
        partition_spec: P,
        dtype,
        mesh: Mesh,
        window_axis: int | None = None,
    ):
        """Validate a multi-window read_slabs request against dataset geometry and mesh."""
        ds_shape, ds_dtype = self._dataset_geom(name)
        slab_shape = tuple(int(s) for s in shape)
        if dtype is None:
            dtype = ds_dtype
        offsets_t, valid_t = _normalize_window_tables(
            name=name, offsets=offsets, valid_shapes=valid_shapes,
            ndim=len(slab_shape))
        if window_axis is not None:
            _validate_disjoint_ascending_windows(
                name=name, offsets=offsets_t, valid_shapes=valid_t,
                window_axis=int(window_axis))
        for w, (off, valid) in enumerate(zip(offsets_t, valid_t)):
            _normalize_valid_shape(
                op=f"read_slabs window {w}", name=name,
                valid_shape=valid, slab_shape=slab_shape,
                offset=off, ds_shape=ds_shape)
        sharding = NamedSharding(mesh, partition_spec)
        axis_count_per_dim, axis_flat = _sharding_to_axis_info(
            sharding, len(slab_shape))
        mesh_shape = tuple(int(mesh.shape[ax]) for ax in mesh.axis_names)
        _validate_block_divisible(
            op="read_slabs", name=name, shape=slab_shape,
            axis_count_per_dim=axis_count_per_dim,
            axis_flat=axis_flat, mesh_shape=mesh_shape)
        divs = _shard_divisors(
            axis_count_per_dim=axis_count_per_dim, axis_flat=axis_flat,
            mesh_shape=mesh_shape, ndim=len(slab_shape))
        per_rank_shape = tuple(s // d for s, d in zip(slab_shape, divs))
        return (ds_shape, dtype, slab_shape, offsets_t, valid_t,
                axis_count_per_dim, axis_flat, mesh_shape, divs, per_rank_shape)


def _shard_divisors(
    *,
    axis_count_per_dim: Sequence[int],
    axis_flat: Sequence[int],
    mesh_shape: Sequence[int],
    ndim: int,
) -> tuple[int, ...]:
    """Per-dim product of the mesh axis sizes sharding that dim (1 = replicated)."""
    divs: list[int] = []
    flat_idx = 0
    for d in range(ndim):
        na = int(axis_count_per_dim[d])
        div = 1
        for k in range(na):
            div *= int(mesh_shape[int(axis_flat[flat_idx + k])])
        flat_idx += na
        divs.append(div)
    return tuple(divs)


def _validate_block_divisible(
    *,
    op: str,
    name: str,
    shape: Sequence[int],
    axis_count_per_dim: Sequence[int],
    axis_flat: Sequence[int],
    mesh_shape: Sequence[int],
) -> None:
    """Reject a ``(shape, spec)`` pair that cannot form equal block shards."""
    divs = _shard_divisors(
        axis_count_per_dim=axis_count_per_dim, axis_flat=axis_flat,
        mesh_shape=mesh_shape, ndim=len(tuple(shape)))
    for d, size in enumerate(tuple(int(s) for s in shape)):
        authenticate_padded_axis(
            size, size, divs[d], name=f"{op} {name!r} dimension {d}")


# ---------------------------------------------------------------------------
# Module-level shard_map kernel factories (read / write)
# ---------------------------------------------------------------------------
# Cached at module scope so all _FfiBackend instances share compiled modules.
# ctx_handle and ds_id travel via runtime posted control (ABI 7), not HLO attrs,
# so one compiled module serves every file, dataset, and process.

def _get_read_sm(mesh, partition_spec, *,
                 mesh_shape, axis_count_per_dim, axis_flat, out_struct):
    """One H5Dread per rank into the donated destination (handler ABI 7).
    Returns a jit'd shard_map; identity-stable via lru_cache so JAX's trace
    cache hits on repeat invocation.  ``out_struct`` is the rank's block."""
    norm_spec = _normalize_spec(partition_spec, len(axis_count_per_dim))
    return _read_sm_cached(mesh, norm_spec, mesh_shape=mesh_shape,
                           axis_count_per_dim=axis_count_per_dim,
                           axis_flat=axis_flat)


@functools.lru_cache(maxsize=None)
def _read_sm_cached(mesh, partition_spec, *, mesh_shape, axis_count_per_dim,
                    axis_flat):
    from ffi.io import ffi_read_call

    def _per_rank(dst_local):
        out = ffi_read_call(
            dst_local, mesh_shape=mesh_shape,
            axis_count_per_dim=axis_count_per_dim, axis_flat=axis_flat)
        return out, out.reshape(-1)[:1]
    sm_bare = shard_map(
        _per_rank, mesh=mesh, in_specs=(partition_spec,),
        out_specs=(partition_spec, P(tuple(mesh.axis_names))),
        check_vma=False)
    return jax.jit(sm_bare, donate_argnums=(0,))


#: Per-rank local byte ceiling below which read destinations are allocated via
#: fresh per-shard ``device_put_process_tiles`` (zero XLA compiles, fresh
#: donatable device buffers) instead of compiling a dedicated zero-fill kernel.
_DEST_HOST_ZERO_BYTES = 16 << 20
#: Per-write and per-handle ceilings for deferring small replicated writes to
#: rank-0 h5py commit (0 XLA compiles, 0 collective H5Dwrite launches, no
#: immediate D2H sync inside write_slab).
_DEFERRED_REPL_WRITE_BYTES = 16 << 20
_DEFERRED_REPL_WRITE_TOTAL = 32 << 20
#: Byte ceiling for serving fully-replicated reads via collective
#: ``phdf5_read_whole`` + host slice/pad + ``device_put_process_local``
#: (0 XLA compiles).
_REPL_READ_WHOLE_BYTES = 16 << 20


@functools.lru_cache(maxsize=None)
def _get_destinations(mesh, specs, shapes, dtypes):
    """ONE dispatch allocating the read destinations (zeros) of a call.

    The read handlers write each destination whole (staging is zeroed, then
    copied in full), so the fill only gives XLA a buffer to donate.  Small
    per-rank destinations (<= ``_DEST_HOST_ZERO_BYTES``) allocate fresh
    local-shard buffers directly without compiling an XLA zero kernel; larger
    slabs fill on device with zero host RAM copy.  Either way each buffer's
    address is ready immediately for ``unsafe_buffer_pointer``.
    """
    shardings = tuple(NamedSharding(mesh, s) for s in specs)
    local_shapes = tuple(shd.shard_shape(sh) for shd, sh in zip(shardings, shapes))
    np_dtypes = tuple(np.dtype(dt) for dt in dtypes)
    local_bytes = sum(math.prod(ls) * dt.itemsize for ls, dt in zip(local_shapes, np_dtypes))
    # On CPU PJRT, ``np.zeros`` is 16-byte aligned and XLA CPU copies it into a
    # 64-byte aligned buffer on donated entry, changing ``unsafe_buffer_pointer``
    # and breaking ABI-7 posted-control address matching.  Keep the zero-compile
    # host-tile fast path on device legs (where ``device_put`` lands in aligned
    # device memory) and use XLA's aligned allocator on CPU.
    is_cpu = str(getattr(mesh.devices.flat[0], "platform", "")).lower() == "cpu"
    if not is_cpu and local_bytes <= _DEST_HOST_ZERO_BYTES:
        def _alloc_local_zeros():
            return tuple(
                device_put_process_tiles(
                    sh, shd, lambda _idx, s=ls, d=dt: np.zeros(s, d))
                for sh, shd, ls, dt in zip(shapes, shardings, local_shapes, np_dtypes))
        return _alloc_local_zeros

    def _alloc_device_zeros():
        return tuple(jnp.zeros(sh, dt) for sh, dt in zip(shapes, dtypes))

    return jax.jit(_alloc_device_zeros, out_shardings=shardings)


def _local_address(a) -> int:
    """This process's device-buffer address of ``a`` (one device per process)."""
    shards = a.addressable_shards
    if len(shards) != 1:
        raise ValueError(
            f"GATE phdf5_posted_control: got: {len(shards)} addressable shards; want: one "
            f"device per process (the FFI tier's geometry); why: a posted control is keyed "
            f"by this rank's one buffer address")
    return int(shards[0].data.unsafe_buffer_pointer())


#: Trailing write-control flag (cpp/phdf5/ctx.h kWriteFlagRequireFinite).
_WRITE_REQUIRE_FINITE = 1


def _mesh_position(mesh) -> int:
    """This process's device's row-major position in ``mesh.devices``: the
    shard index of an axis sharded over ``tuple(mesh.axis_names)``."""
    mine = [i for i, d in enumerate(mesh.devices.flat)
            if d.process_index == jax.process_index()]
    if len(mine) != 1:
        raise ValueError(
            f"GATE phdf5_posted_control: got: {len(mine)} devices of this process in "
            f"the mesh; want: one device per process (the FFI tier's geometry)")
    return mine[0]


def _posted(platform, address, kind, values, call):
    """Post ``values`` under ``address`` and make the call; withdraw the post if
    the call raised before its handler took it (ctx.h POSTED CONTROL)."""
    from ffi.common import ffi_loader
    ffi_loader.phdf5_post_control(address, kind, values, platform=platform)
    try:
        return call()
    except BaseException:
        ffi_loader.phdf5_retract_control(address, kind, platform=platform)
        raise


def _local_block_shape(shape, axis_count_per_dim, axis_flat, mesh_shape):
    """One rank's equal block of ``shape``: each dim divided by the product of
    the mesh sizes of the axes sharding it (the read handlers' ``mem_dims``)."""
    local, flat = list(int(s) for s in shape), 0
    for d in range(len(local)):
        na = axis_count_per_dim[d]
        if na > 0:
            div = 1
            for k in range(na):
                div *= int(mesh_shape[axis_flat[flat + k]])
            local[d] //= div
            flat += na
    return tuple(local)


def _disjoint_waves(batch):
    """Split read_multi requests into waves with one request per dataset.

    H5Dread_multi permits each unique dataset only once, even for disjoint
    selections (HDF5 1.14.3 refuses duplicate dataset addresses). A sparse
    parent round can read several runs of one dataset: identical requests are
    read once and aliased (``(i, j)`` = request i takes j's immutable value),
    while distinct requests of that dataset go in separate waves. Different
    datasets still batch together. The request metadata is rank-identical.
    """
    first, aliases, waves = {}, [], []
    for entry in batch:
        i, name, off, vshape, st = entry
        key = (name, tuple(off), tuple(vshape), tuple(st.shape), str(st.dtype))
        if key in first:
            aliases.append((i, first[key]))
            continue
        first[key] = i
        for wave in waves:
            if not any(n == name for _, n, *_ in wave):
                wave.append(entry)
                break
        else:
            waves.append([entry])
    return aliases, waves


def _get_read_multi_sm(mesh, partition_spec, *, mesh_shape, axis_count_per_dim,
                       axis_flat, out_structs):
    """N reads in ONE ``PhdfReadMulti`` handler into N donated destinations;
    returns ``(*outs, done)``.

    Keyed on geometry and ``(n, big)`` only (the ctx, dataset ids, origins and
    destination addresses are the posted control), so a constructor's rounds share
    one executable.  ``done`` is one element per rank sliced from the largest
    output in the same program: ready exactly when the rank's read has landed,
    holding none of its bytes (the k-chunk union reader's token, ``ffi.io``).
    """
    n = len(out_structs)
    big = max(range(n), key=lambda i: math.prod(out_structs[i].shape))
    norm_spec = _normalize_spec(partition_spec, len(axis_count_per_dim))
    return _read_multi_sm_cached(
        mesh, norm_spec, mesh_shape=mesh_shape,
        axis_count_per_dim=axis_count_per_dim, axis_flat=axis_flat,
        n=n, big=big)


@functools.lru_cache(maxsize=None)
def _read_multi_sm_cached(mesh, partition_spec, *, mesh_shape, axis_count_per_dim,
                          axis_flat, n, big):
    from ffi.io import ffi_read_multi_call

    def _per_rank(*dsts):
        outs = ffi_read_multi_call(
            dsts, mesh_shape=mesh_shape,
            axis_count_per_dim=axis_count_per_dim, axis_flat=axis_flat)
        return (*outs, outs[big].reshape(-1)[:1])
    return jax.jit(shard_map(
        _per_rank, mesh=mesh, in_specs=(partition_spec,) * n,
        out_specs=(*([partition_spec] * n), P(tuple(mesh.axis_names))),
        check_vma=False), donate_argnums=tuple(range(n)))



#: AOT executables of ``_get_write_sm`` callables, keyed on the callable and
#: the operands' (shape, dtype, sharding).  Same key space as that cache: a
#: handful of write signatures per run.
_COMPILED_WRITES: dict = {}
_COMPILED_WRITES_LOCK = threading.Lock()


def _compiled_write(sm, *args):
    """The compiled write executable for these operands, built on THIS thread.

    The lock makes the
    check-and-build one step for two SlabIO objects on two threads.
    """
    key = (sm, *((tuple(a.shape), a.dtype,
                  (a.sharding.mesh, _normalize_spec(a.sharding.spec, len(a.shape)))
                  if isinstance(getattr(a, "sharding", None), NamedSharding)
                  else a.sharding,
                  bool(getattr(a, "weak_type", False))) for a in args))
    with _COMPILED_WRITES_LOCK:
        compiled = _COMPILED_WRITES.get(key)
        if compiled is None:
            compiled = _COMPILED_WRITES[key] = sm.lower(*args).compile()
    return compiled


def _get_write_sm(mesh, in_specs, *,
                  mesh_shape, axis_count_per_dim, axis_flat,
                  independent):
    norm_spec = _normalize_spec(in_specs, len(axis_count_per_dim))
    return _get_write_sm_cached(
        mesh, norm_spec, mesh_shape=mesh_shape,
        axis_count_per_dim=axis_count_per_dim, axis_flat=axis_flat,
        independent=bool(independent))


@functools.lru_cache(maxsize=None)
def _get_write_sm_cached(mesh, in_specs, *,
                         mesh_shape, axis_count_per_dim, axis_flat,
                         independent):
    """One H5Dwrite per rank.
    ``independent`` is the transfer mode (:func:`_file_order_plan`)."""
    from ffi.io import ffi_write_call

    def _per_rank(A_local):
        return ffi_write_call(
            A_local,
            mesh_shape=mesh_shape,
            axis_count_per_dim=axis_count_per_dim,
            axis_flat=axis_flat,
            independent=independent,
        )
    sm_bare = shard_map(
        _per_rank, mesh=mesh,
        in_specs=(in_specs,), out_specs=P(),
        check_vma=False,
    )
    return jax.jit(sm_bare)


# ---------------------------------------------------------------------------
# Dataset attributes (deferred to rank-0 h5py commit on close)
# ---------------------------------------------------------------------------
def _snapshot_deferred_value(value):
    """Return an owned copy of mutable/deletable values queued for deferred commit.

    Detaches ``jax.Array`` (owned device copy, no host sync, no compile) and
    ``np.ndarray`` (owned host copy) so callers may safely mutate or ``.delete()``
    the source before ``SlabIO.close()`` runs ``_publish_metadata``.
    """
    if isinstance(value, jax.Array):
        from lxkit import device_copy
        return device_copy(value)
    if isinstance(value, np.ndarray):
        return np.array(value, copy=True)
    if isinstance(value, list):
        return [_snapshot_deferred_value(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_snapshot_deferred_value(v) for v in value)
    if isinstance(value, bytearray):
        return bytes(value)
    return value


def _snapshot_deferred_attrs(attrs: dict) -> dict:
    """Return a new attrs dict with all mutable/deletable array values snapshotted."""
    return {k: _snapshot_deferred_value(v) for k, v in attrs.items()}


def _host_attr_value(value):
    """Return host value for h5py attribute assignment (preserving Python str)."""
    if isinstance(value, (str, bytes, bool, int, float,
                          np.generic, np.ndarray)):
        return value
    if isinstance(value, jax.Array):
        return np.asarray(jax.device_get(value))
    if isinstance(value, (list, tuple)):
        items = [_host_attr_value(v) for v in value]
        if items and all(isinstance(x, str) for x in items):
            return items
        return np.asarray(items)
    return np.asarray(jax.device_get(value))


def _apply_dataset_attrs(h5, pending) -> None:
    """Stamp ``pending`` ``[(dataset_name, attrs_dict[, create_group]), ...]`` onto open ``h5``."""
    for item in pending:
        if len(item) == 3:
            name, attrs, create_group = item
        else:
            name, attrs = item
            create_group = False
        if name not in h5:
            if create_group:
                ds = h5.require_group(name)
            else:
                raise KeyError(
                    f"SlabIO: {os.path.basename(h5.filename)} has no dataset "
                    f"{name!r} to stamp {sorted(attrs)} onto.  The attrs were "
                    f"handed to create_dataset({name!r}, ...), so the dataset "
                    f"should exist — refusing to drop them silently, which is "
                    f"the defect this path was written to close.")
        else:
            ds = h5[name]
        for key, value in attrs.items():
            ds.attrs[key] = _host_attr_value(value)


def _materialize_replicated_host(value) -> np.ndarray:
    """Read a replicated device array (or host ndarray) to host without cross-process gather."""
    if isinstance(value, jax.Array):
        shards = getattr(value, "addressable_shards", None)
        if shards:
            return np.asarray(shards[0].data)
        return np.asarray(jax.device_get(value))
    return np.asarray(value)


def _publish_metadata(path, attrs, ds_attrs, slab_writes=(), *, commit: bool = True) -> None:
    """Publish deferred small metadata, replicated slabs, and the receipt after data close.

    Both transports call this only after closing and releasing their data
    handle successfully. Device metadata and deferred replicated slabs are
    materialized and finite-checked on every rank before rank 0 reopens the
    file; the completion receipt is written last when ``commit=True``.
    """
    from common.collectives import rank0_transaction
    from .commit_state import open_h5_settled, set_commit_state
    from .hdf5_owner import STACK_H5PY, open_scope

    deferred_hosts, dataset_attr_hosts, deferred_slab_hosts = [], [], []

    def materialize():
        for name, off, vshape, value, require_finite in slab_writes:
            host = _materialize_replicated_host(value)
            piece = np.ascontiguousarray(host[tuple(slice(0, int(v)) for v in vshape)])
            if (require_finite and np.issubdtype(piece.dtype, np.inexact)
                    and not np.isfinite(piece).all()):
                raise RuntimeError(
                    f"GATE slab_io_write_finite: got: a non-finite value in {name!r}; "
                    f"want: finite slab data")
            deferred_slab_hosts.append((name, off, vshape, piece))
        deferred_hosts.extend((name, np.asarray(jax.device_get(value)))
                              for name, value in attrs)
        for item in ds_attrs:
            if len(item) == 3:
                name, values, create_grp = item
                dataset_attr_hosts.append((
                    name,
                    {key: _host_attr_value(value) for key, value in values.items()},
                    bool(create_grp),
                ))
            else:
                name, values = item
                dataset_attr_hosts.append((
                    name,
                    {key: _host_attr_value(value) for key, value in values.items()},
                ))

    def publish():
        with open_scope(path, STACK_H5PY, "a", where="SlabIO metadata publication"), \
                _journal.op_scope("attr_w", path, stack=_J_H5PY,
                                  mode="a", cnt=(len(attrs), len(ds_attrs))), \
                open_h5_settled(path, "a") as h5:
            for name, off, vshape, piece in deferred_slab_hosts:
                dst_slices = tuple(
                    slice(int(o), int(o) + int(v)) for o, v in zip(off, vshape))
                h5[name][dst_slices] = piece
            for name, host in deferred_hosts:
                if name in h5:
                    del h5[name]
                h5.create_dataset(name, data=host)
            _apply_dataset_attrs(h5, dataset_attr_hosts)
            h5.flush()
            if commit:
                set_commit_state(h5, True)

    rank0_transaction(path, stage="SlabIO.metadata_commit",
                      validate=materialize, write=publish)


# ---------------------------------------------------------------------------
# Backend
# ---------------------------------------------------------------------------
class _CollectiveLane:
    """The process's ONE queue for asynchronous collective HDF5 work.

    Every ``_FfiBackend`` in a process writes through this lane, so the
    collective ``H5Dwrite`` calls leave in program order, which is the same
    on every rank.  With one worker thread per handle, two handles' writes
    reached MPI-IO concurrently and each rank matched them in its own order:
    three ``SlabIO(mode="w")`` handles with queued writes deadlocked a CrI3
    run (26 min at 0 B/s).  HDF5 is also not thread-safe across files, so a
    handle's synchronous entry point must not run beside another handle's writer.

    The rule, at every entry point that touches HDF5 (they all drain first, through
    :meth:`_LaneSlot.drain`): every handle's queued writes and in-flight
    async union reads finish before this handle's HDF5 call.  The native read
    worker can still be inside HDF5 after ``read_slabs`` returns.  Writer
    errors stay per handle.
    """

    queued_write_inputs = 2

    def __init__(self):
        self._dispatcher = None
        self._owner = None                   # the slot whose writes are queued
        self._reads: dict[int, list] = {}    # id(slot) -> in-flight reads

    def _worker(self):
        if self._dispatcher is None:
            from common.async_io import AsyncDispatcher
            self._dispatcher = AsyncDispatcher(
                name="phdf5-collective-lane", maxsize=self.queued_write_inputs)
        return self._dispatcher

    def _finish_reads(self) -> None:
        # HDF5 calls may not overlap even on the same file.  The native
        # union reader is asynchronous, so a following metadata operation,
        # synchronous read or write must wait for its Promise as well.
        for key in list(self._reads):
            live = [m for m in self._reads.pop(key) if not m.is_ready()]
            if live:
                jax.block_until_ready(live)

    def quiesce(self, slot) -> None:
        """Every queued write and in-flight read is done before HDF5 entry."""
        if self._owner is not None:
            self._worker().drain()
            self._owner = None
        self._finish_reads()

    def submit(self, slot, task) -> None:
        """Queue ``slot``'s collective ``task`` behind every earlier one."""
        if self._owner is not None and self._owner is not slot:
            self._worker().drain()
        self._finish_reads()
        self._owner = slot
        self._worker().submit(slot._run(task))

    def pending(self, slot) -> int:
        return self._worker().pending if self._owner is slot else 0

    def track_read(self, slot, done) -> None:
        """Remember an async union read until the next HDF5 entry point waits.

        ``done`` is the reader's own completion token (``ffi.io``): ready
        only when the read has landed, and it does not keep the result's
        buffer alive (a psi read is ~psi/P per rank).
        """
        live = [m for m in self._reads.get(id(slot), []) if not m.is_ready()]
        self._reads[id(slot)] = live + [done]

    def release(self, slot) -> None:
        """At close: nothing of ``slot`` is left in the lane."""
        if self._owner is slot:
            self._worker().drain()
            self._owner = None
        live = [m for m in self._reads.pop(id(slot), []) if not m.is_ready()]
        if live:
            jax.block_until_ready(live)


_LANE = _CollectiveLane()


def quiesce_pending_io() -> None:
    """Finish posted native HDF5 operations before an external reader.

    This only waits for already submitted work. With an idle lane it opens
    no handle, starts no worker, initializes no backend and communicates
    nothing, so rank-local metadata consumers may call it safely.
    """
    _LANE.quiesce(None)


class _LaneSlot:
    """One handle's entry point to the lane, with the old per-handle dispatcher API.

    ``submit``/``drain``/``pending``/``close`` go through :data:`_LANE`;
    ``error`` is this handle's first writer error, STICKY and never raised
    by a drain (``common.async_io``: a rank that leaves the write sequence
    strands its peers inside the collective).
    """

    def __init__(self):
        self.error: BaseException | None = None

    def _run(self, task):
        def run():
            try:
                task()
            except BaseException as exc:                  # noqa: BLE001
                if self.error is None:
                    self.error = exc
        return run

    def submit(self, task) -> None:
        _LANE.submit(self, task)

    def drain(self) -> None:
        _LANE.quiesce(self)

    @property
    def pending(self) -> int:
        return _LANE.pending(self)

    def close(self) -> None:
        _LANE.release(self)


class _FfiBackend(_DatasetGeometry):
    """Collective MPI-IO SlabIO backend."""

    #: Which HDF5 library instance this backend's operations go through, in
    #: the vocabulary ``file_io.hdf5_owner`` and ``file_io.h5_journal``
    #: share.  ``file_io.slab_io`` stamps its own journal lines with this
    #: rather than with a module constant of its own — an entry point that names a
    #: library its backend does not use defeats the instrument whose entire
    #: subject is which library touched the file.
    journal_stack = _J_FFI

    def __init__(
        self,
        path: str,
        mesh: Mesh,
        *,
        mode: str,
        expected_bytes: int | None = None,
        skip_commit_check: bool = False,
    ) -> None:
        # ``mode`` carries NO DEFAULT, for the reason ``SlabIO`` and
        # ``ffi.io.open_file`` carry none: a default of ``"w"`` sends a
        # caller that forgot the keyword down the replace path (rank-0
        # unlink + H5Fcreate TRUNC) and destroys the file it meant to read.
        # The public entry point carries no default either; this is the same
        # entry point one layer down, where a future direct constructor would
        # walk into it again.
        # Lazy import — keeps file_io importable without the FFI built.
        from ffi.io import open_file as _open_file, close_file as _close_file
        from ffi.common import ffi_loader as _loader

        self._open_file = _open_file
        self._close_file = _close_file
        self._loader = _loader

        # Refuse HERE, before the inode is touched, if this stack cannot
        # serve the tile path.  One probe, cached per process.  There is
        # nothing to demote to, which is the whole 2026-08-06 change: the
        # router that used to answer this question by picking a lesser
        # transport has no lesser transport left to pick.
        assert_available()
        # Native slab timing rides the debug switch the C++ side reads
        # (context.cc), on a provider that exports lrx_phdf5_close_timed.
        self._timing_enabled = (_env_flag("LORRAX_DEBUG_PRINT", False)
                                and self._loader.has_phdf5_timing())

        self.path = path
        self.mesh = mesh
        self.mode = mode
        self._expected_bytes = (
            None if expected_bytes is None else max(0, int(expected_bytes))
        )
        if mode != "r":
            # Refuse another live context before append metadata changes or
            # mode='w' replaces the inode.  open_file checks again at the
            # collective native-open boundary.
            from ffi.io import assert_writable_open_available
            assert_writable_open_available(path)
            _assert_shared_directory(path)
        if (mode == "a" and not skip_commit_check) or (
            mode == "r" and not skip_commit_check and not _is_prechecked_ro(path)
        ):
            # Invalidate an append before MPI-IO can mutate old committed data.
            # A reader checks before opening the collective handle as well,
            # unless the caller (e.g. WfnLoader) already opened and commit-checked
            # this exact read-only path via open_h5_settled.
            from common.collectives import rank0_transaction
            from .commit_state import assert_committed, set_commit_state

            def _preflight_file():
                if os.path.exists(path):
                    from .hdf5_owner import STACK_H5PY, open_scope
                    with open_scope(path, STACK_H5PY, mode,
                                    where="SlabIO commit-state preflight"), \
                            open_h5_settled(path, mode) as h5:
                        assert_committed(h5, path=path)
                        if mode == "a":
                            set_commit_state(h5, False)

            rank0_transaction(path, stage="SlabIO.open", write=_preflight_file)
        elif mode == "w":
            # mode='w' must REPLACE the inode (rank-0 unlink + single barrier):
            # Lustre layout is fixed at inode create, so H5Fcreate(TRUNC)
            # over an old file silently keeps its stripe count and the
            # MPI_Info striping hints no-op.  _replace_inode_for_write already
            # ends with _barrier("slab_io_replace_inode").
            # Guard explicitly so mode='a' (including skip_commit_check=True
            # reopen from contig resume) can never wipe an existing file.
            if mode != "w":
                raise RuntimeError(
                    f"SlabIO._FfiBackend: refusing _replace_inode_for_write for mode={mode!r}"
                )
            _replace_inode_for_write(
                path, expected_bytes=self._expected_bytes, mode=mode,
            )
        # Resolve (and validate) the striping policy for the log line.  The C++
        # writer derives the same layout from the world size, or reads the
        # operator's LORRAX_PHDF5_STRIPE_* itself; nothing is exported, since
        # an environment write here raced native getenv (runtime.env_guard).
        if mode == "w" and self._expected_bytes is not None:
            _sc, _su = size_aware_stripe_policy(
                int(jax.process_count()), self._expected_bytes)
        else:
            _sc, _su = _resolve_striping()
        self._stripe_layout = (int(_sc), int(_su)) if _sc > 0 else None
        if mode == "w":
            log.debug(f"  [SlabIO.phdf5_ffi] {os.path.basename(path)} mode={mode} "
                      f"ranks={jax.process_count()} stripe_count={_sc} "
                      f"stripe_unit={_su} B (policy; "
                      f"LORRAX_PHDF5_STRIPE_COUNT/_SIZE_FS override)")
        elif mode == "r":
            # Large reads always disclose the actual inode layout.  Small
            # reads retain the historical debug-only line.  The helper
            # de-duplicates repeated dataset opens of the same file.
            _announce_read_layout(path)
        # ONE HDF5 LIBRARY INSTANCE PER OPEN FILE (audit A1; claims/0110).
        # Declared BEFORE the collective open, so a path h5py already
        # holds open in a way that can write is refused by name here
        # instead of surfacing as "file signature not found" or a native
        # segfault later.  ``file_io.hdf5_owner`` owns the rule and the
        # message; this line owns only "the FFI is opening this path now".
        from .hdf5_owner import STACK_FFI, note_close, note_open
        self._owner_token: int | None = note_open(
            path, STACK_FFI, mode,
            where=f"SlabIO/_FfiBackend({os.path.basename(path)}, "
                  f"mode={mode!r})")
        try:
            # ISSUE-TIME journal line: this is the last Python statement
            # before ``H5Fopen``/``H5Fcreate``, and the handle it is about
            # to return cannot appear on it (SlabIO writes the completion
            # line that carries the handle).
            # H5Fopen/H5Fcreate is collective: no queued write of another
            # handle may be on the wire beside it (_CollectiveLane).
            _LANE.quiesce(None)
            with _journal.op_scope("open", path, stack=_J_FFI, mode=mode):
                self.fh: int = self._open_file(path, mesh=mesh, mode=mode)
            # ``open_file`` has now brought MPI up (context.cc::
            # ensure_mpi_initialized).  Ask it how big the world REALLY is
            # before a single hyperslab is derived from
            # jax.process_count().  See _assert_mpi_world for the
            # measurement this exists for.
            _assert_mpi_world(mesh)
            if mode == "w" and _rank0() and _sc > 0:
                # The hint is a request; the inode is the fact.  Say so when
                # they differ, in every run, so a one-stripe scratch file is
                # visible in the log instead of inferred from its wall time.
                got = file_stripe_layout(path)
                if got is not None and got != (_sc, _su):
                    log.warning(
                        f"[SlabIO.phdf5_ffi] {os.path.basename(path)} "
                        f"was created {got[0]} x {got[1]} B but the policy "
                        f"requested {_sc} x {_su} B (Lustre clamps a count "
                        f"above its OST count; 1 x 1 MiB means the MPI-IO "
                        f"hints were ignored).",
                        extra=log_message(
                            "slabio_stripe_mismatch",
                            found=("created layout", f"{got[0]} x {got[1]} B"),
                            needs=f"{_sc} x {_su} B"))
        except BaseException:
            # An open that failed holds nothing; leaving it registered
            # would refuse every later legitimate open on this path.
            note_close(path, self._owner_token)
            self._owner_token = None
            raise
        self._ds_ids: dict[str, int] = {}
        self._geom_init()
        # Deferred metadata and small replicated slabs landed by rank-0 h5py
        # reopen after collective H5Fclose (0 XLA compiles for replicated metadata).
        self._deferred_attrs: list[tuple[str, object]] = []
        self._deferred_ds_attrs: list[tuple] = []
        self._deferred_slab_writes: list[tuple[str, tuple[int, ...], tuple[int, ...], object, bool]] = []
        self._deferred_slab_bytes: int = 0
        self._deferred_slab_names: set[str] = set()
        self._phdf5_written_names: set[str] = set()
        # This handle's slot in the process-wide collective lane (_CollectiveLane,
        # bounded queue K=2 to cap retained device write inputs).
        self._dispatcher = _LaneSlot()
        self._queued_bytes: int = 0
        self._writes_submitted: int = 0
        self._writes_agreed: int = 0
        if mode != "r":
            from .commit_state import COMMIT_STATE
            self.create_dataset(COMMIT_STATE, shape=(1,), dtype=np.int32)
            # The native DCPL uses H5D_FILL_TIME_NEVER. Persist zero
            # before callers can enqueue tensors. Rank 0 owns the logical
            # element; every other rank participates with an empty slab.
            count = int(mesh.size)
            sharding = NamedSharding(mesh, P(tuple(mesh.axis_names)))
            # Cached tiny device constant: no per-open compile or host table.
            pending = _commit_zeros(sharding, count)
            try:
                self.write_slab(COMMIT_STATE, pending)
                self._drain_pending()
            except BaseException as exc:
                self._context_error = exc
            if getattr(self, "_context_error", None) is None:
                # Worker errors are sticky and never raised by the drain.
                self._context_error = self._dispatcher.error
            # Construction precedes __enter__: an initialization failure
            # must itself bring every rank through collective close.
            from common.collectives import agree_io_error
            try:
                agree_io_error(getattr(self, "_context_error", None),
                               path=path, stage="SlabIO.initialize_receipt")
            except BaseException:
                self.close()
                raise
            self._writes_agreed = self._writes_submitted

    # ------------------------------------------------------------------
    def create_dataset(
        self,
        name: str,
        *,
        shape: Sequence[int],
        dtype,
        attrs: dict | None = None,
    ) -> None:
        # ``phdf5_ensure_dataset`` is a collective HDF5 op (H5Dcreate)
        # that goes through the same MPI file handle as the writer
        # thread's H5Dwrite.  If we issue it while the writer is still
        # in flight, MPI's datatype-cache state on the file handle
        # interleaves and the next H5Dwrite trips ``MPI_File_set_view:
        # Invalid datatype``.  Drain first.
        #
        # This drain is where a multi-dataset file spends most of its
        # write time — the previous dataset's H5Dwrite completes HERE,
        # not in close() — and it used to be silent, which is why the
        # caller-side per-dataset timing in file_io.tagged_arrays
        # attributed one tensor's transfer to the next dataset in the
        # file.  The optional service timer includes this wait in create's
        # API duration and reports native H5Dwrite time separately.
        self._drain_pending()
        # ``phdf5_ensure_dataset`` REFUSES (on every rank — it is
        # collective and its inputs are replicated) when the dataset
        # exists at a different shape or dtype, and reuses it when they
        # match: decisions.md 2026-08-04.  That refusal is what makes the
        # geometry recorded below authoritative.
        with _journal.op_scope("create", self.path, stack=_J_FFI, ds=name,
                               cnt=tuple(int(s) for s in shape),
                               mode=self.mode, handle=self.fh):
            ds_id = self._loader.phdf5_ensure_dataset(
                self.fh, name, tuple(int(s) for s in shape),
                str(jnp.dtype(dtype).name),
            )
        self._ds_ids[name] = ds_id
        self._remember_geom(name, shape, jnp.dtype(dtype))
        if attrs:
            self._deferred_ds_attrs.append((name, _snapshot_deferred_attrs(attrs)))

    # ------------------------------------------------------------------
    def _drain_pending(self) -> int:
        """Block until all queued write tasks finish; return their bytes.

        Never raises a sticky writer error (agreed collectively in ``close``
        or ``_drain_for_read``).
        """
        self._dispatcher.drain()
        nbytes, self._queued_bytes = self._queued_bytes, 0
        return nbytes

    def _drain_for_read(self) -> None:
        """Drain queued writes and agree on any sticky writer error before reading."""
        self._drain_pending()
        if self.mode == "r" or self._writes_submitted == self._writes_agreed:
            return
        self._writes_agreed = self._writes_submitted
        from common.collectives import agree_io_error
        agree_io_error(self._dispatcher.error, path=self.path,
                       stage="SlabIO.read_after_write")

    # ------------------------------------------------------------------
    def _introspect_dataset(self, name: str) -> tuple[tuple[int, ...], "np.dtype"]:
        """Return ``(shape, dtype)`` of an existing dataset via the live FFI handle (cached)."""
        cache = getattr(self, "_introspect_cache", None)
        if cache is None:
            cache = {}
            self._introspect_cache = cache
        if name in cache:
            return cache[name]
        if not self._loader.has_phdf5_metadata_api(self._platform()):
            raise RuntimeError(
                f"SlabIO({os.path.basename(self.path)}): loaded FFI library lacks "
                f"lrx_phdf5_dataset_geometry; rebuild the FFI library.")
        # Collective H5Dopen: drain queued async writes first.
        self._drain_pending()
        with _journal.op_scope("attr_r", self.path, stack=_J_FFI,
                               ds=name, mode=self.mode, handle=self.fh):
            shape, dtype_name = self._loader.phdf5_dataset_geometry(
                self.fh, name, platform=self._platform())
        got = (tuple(int(s) for s in shape), np.dtype(dtype_name))
        cache[name] = got
        return got

    def _platform(self) -> str | None:
        """Return the FFI platform key owning ``self.fh``."""
        from ffi.io import platform_for_handle
        return platform_for_handle(self.fh)

    def _overlay_deferred_host(self, name: str, host_arr: np.ndarray,
                               off: tuple[int, ...], vshape: tuple[int, ...]) -> np.ndarray:
        """Overlay any pending deferred replicated writes for ``name`` onto ``host_arr``."""
        if name not in getattr(self, "_deferred_slab_names", ()):
            return host_arr
        from common.collectives import agree_io_error
        err = None
        pieces = []
        for w_name, w_off, w_vshape, val, req_finite in self._deferred_slab_writes:
            if w_name != name:
                continue
            host = _materialize_replicated_host(val)
            piece = host[tuple(slice(0, int(v)) for v in w_vshape)]
            if (req_finite and np.issubdtype(piece.dtype, np.inexact)
                    and not np.isfinite(piece).all() and err is None):
                err = RuntimeError(
                    f"GATE slab_io_write_finite: got: a non-finite value in {name!r}; "
                    f"want: finite slab data")
            pieces.append((w_off, w_vshape, piece))
        agree_io_error(err, path=self.path, stage="SlabIO.read_after_write")
        out = np.array(host_arr, copy=True)
        for w_off, w_vshape, piece in pieces:
            dst_sl, src_sl = [], []
            empty = False
            for o, v, wo, wv in zip(off, vshape, w_off, w_vshape):
                lo = max(int(o), int(wo))
                hi = min(int(o) + int(v), int(wo) + int(wv))
                if hi <= lo:
                    empty = True
                    break
                dst_sl.append(slice(lo - int(o), hi - int(o)))
                src_sl.append(slice(lo - int(wo), hi - int(wo)))
            if not empty:
                out[tuple(dst_sl)] = piece[tuple(src_sl)].astype(out.dtype, copy=False)
        return out

    def _flush_deferred_for(self, name: str) -> None:
        """Flush pending deferred replicated writes for ``name`` via collective PHDF5."""
        if name not in getattr(self, "_deferred_slab_names", ()):
            return
        keep, pending = [], []
        for entry in self._deferred_slab_writes:
            if entry[0] == name:
                pending.append(entry)
            else:
                keep.append(entry)
        self._deferred_slab_writes = keep
        self._deferred_slab_names.discard(name)
        ds_shape, _ = self._dataset_geom(name)
        mesh_shape = tuple(int(self.mesh.shape[ax]) for ax in self.mesh.axis_names)
        for w_name, w_off, w_vshape, val, req_finite in pending:
            if isinstance(val, jax.Array):
                arr = val
            else:
                host = np.asarray(val)
                arr = device_put_process_local(host, _replicated_sharding(self.mesh, host.ndim))
            self._deferred_slab_bytes = max(0, self._deferred_slab_bytes - int(arr.nbytes))
            self._dispatch_write(w_name, arr, w_off, w_vshape, ds_shape, mesh_shape,
                                 independent=False, require_finite=req_finite)
        self._phdf5_written_names.add(name)

    def _read_replicated_via_whole(self, name: str, ds_shape: tuple[int, ...], dtype,
                                   off: tuple[int, ...], read_shape: tuple[int, ...],
                                   vshape: tuple[int, ...], sharding: NamedSharding,
                                   *, as_numpy: bool = False):
        """Read a fully-replicated small slab via ``phdf5_read_whole`` (0 XLA compiles)."""
        np_dt = np.dtype(dtype)
        if math.prod(read_shape) == 0:
            host_out = np.zeros(read_shape, dtype=np_dt)
            return host_out if as_numpy else device_put_process_local(host_out, sharding)
        whole = self._loader.phdf5_read_whole(
            self.fh, name, shape=ds_shape, dtype_name=str(np_dt.name),
            platform=self._platform())
        if name in getattr(self, "_deferred_slab_names", ()):
            whole = self._overlay_deferred_host(name, whole, (0,) * len(ds_shape), ds_shape)
        valid_slice = whole[tuple(
            slice(int(o), int(o) + int(v)) for o, v in zip(off, vshape))]
        if tuple(vshape) == tuple(read_shape):
            host_out = np.ascontiguousarray(valid_slice)
        else:
            host_out = np.zeros(read_shape, dtype=np_dt)
            host_out[tuple(slice(0, int(v)) for v in vshape)] = valid_slice
        return host_out if as_numpy else device_put_process_local(host_out, sharding)

    def read_whole(self, name: str, *, dtype=None):
        """Collectively read a small replicated dataset (including rank-0 scalars) via FFI."""
        self._drain_for_read()
        shape, ds_dtype = self._dataset_geom(name)
        want = np.dtype(dtype) if dtype is not None else np.dtype(ds_dtype)
        if not self._loader.has_phdf5_metadata_api(self._platform()):
            raise RuntimeError(
                f"SlabIO.read_small({name!r}): loaded FFI library lacks "
                f"lrx_phdf5_read_whole; rebuild the FFI library.")
        out = self._loader.phdf5_read_whole(
            self.fh, name, shape=shape, dtype_name=str(want.name),
            platform=self._platform())
        if shape and name in getattr(self, "_deferred_slab_names", ()):
            out = self._overlay_deferred_host(name, out, (0,) * len(shape), shape)
        return out

    def _ds_id(self, name: str, readonly: bool = False) -> int:
        if name in self._ds_ids:
            return self._ds_ids[name]
        # ``phdf5_open_dataset_ro`` is collective on the file handle
        # — same MPI rendezvous + datatype-cache hazard as
        # ``phdf5_ensure_dataset`` (see :meth:`create_dataset`).
        self._drain_pending()
        if readonly:
            with _journal.op_scope("open", self.path, stack=_J_FFI, ds=name,
                                   mode="r", handle=self.fh):
                ds_id = self._loader.phdf5_open_dataset_ro(self.fh, name)
        else:
            raise RuntimeError(
                f"dataset '{name}' not registered — call create_dataset first")
        self._ds_ids[name] = ds_id
        return ds_id

    def _dataset_geom(self, name: str) -> tuple[tuple[int, ...], "np.dtype"]:
        """``(shape, dtype)`` of ``name``, from the record where possible.

        The record FIRST, and the serial-h5py introspect only for a
        dataset this handle did not create.  That ordering is not a
        micro-optimisation: opening this path with h5py while the same
        file is open for collective MPI-IO writing reads a superblock
        that is not durable yet, and h5py fails with "file signature not
        found" (measured, job 7888644 probe/raw, when an unconditional
        introspect was tried here).  A dataset this handle created is
        already described by the record, so the read-after-write-on-one-
        handle case never reaches the file.
        """
        got = self._ds_geom.get(str(name))
        if got is not None:
            return got
        shape, dtype = self._introspect_dataset(name)
        self._remember_geom(name, shape, dtype)
        return tuple(int(s) for s in shape), np.dtype(dtype)

    # ------------------------------------------------------------------
    # FFI write padding contract: shard ``A`` with equal local blocks,
    # then let C++ clip each rank's file hyperslab to ``valid_shape``,
    # which SlabIO derives from the dataset's own extent.
    @property
    def retained_previous_write_inputs(self):
        return _LANE.queued_write_inputs + 1  # queued plus the worker; caller separate

    def write_device_scratch(self, name, value):
        """Per-rank new device bytes of ``write_slab(name, value)`` at offset 0.

        The route is ``write_slab``'s own (:func:`_write_route`): a collective or
        as-is write costs its write call; a file-order piece plan adds the
        bounded row exchange it runs (:func:`_file_order_piece_bytes`).  An
        operand whose per-rank file runs are below ``_FILE_ORDER_MIN_RUN`` --
        a small ζ tile at P > 1 -- takes the piece route.  Input retention
        (the lane's capacity above) and host pinned staging are the caller's.
        Programs are compiled, never run; no field is dispatched or read.
        """
        from runtime.aot_memory import compiled_new_bytes
        from .commit_state import COMMIT_STATE
        shape = tuple(int(v) for v in value.shape)
        ds = self._known_shape(name)
        if ds is None:
            raise ValueError("write_device_scratch needs registered dataset geometry")
        if (name != COMMIT_STATE
                and isinstance(getattr(value, "sharding", None), NamedSharding)
                and value.sharding.is_fully_replicated
                and math.prod(shape) * np.dtype(value.dtype).itemsize <= _DEFERRED_REPL_WRITE_BYTES):
            return 0
        valid = tuple(min(a, b) for a, b in zip(shape, ds))
        mesh_shape = tuple(self.mesh.shape[a] for a in self.mesh.axis_names)

        def call(x, independent):
            counts, flat = _sharding_to_axis_info(x.sharding, len(x.shape))
            sm = _get_write_sm(self.mesh, x.sharding.spec, mesh_shape=mesh_shape,
                               axis_count_per_dim=counts, axis_flat=flat,
                               independent=independent)
            return compiled_new_bytes(_compiled_write(sm, x))

        plan = _write_route(shape, valid, value.sharding.spec,
                            np.dtype(value.dtype).itemsize, self.mesh, ds,
                            stripe_layout=getattr(self, "_stripe_layout", None))
        if plan in (None, "as-is"):
            return call(value, plan == "as-is")
        if isinstance(plan, tuple) and plan[0] == "lead_as_is":
            _, j_axis, lead_or_steps = plan
            steps = _lead_as_is_steps(j_axis, valid, lead_or_steps)
            schedule = _piece_schedule(j_axis, valid, steps, int(shape[j_axis]), clamp_k=False)
            take = _lead_as_is_take(
                self.mesh, shape, value.dtype, j_axis, steps, value.sharding.spec, schedule)
            counter = jax.ShapeDtypeStruct((), jnp.int32, sharding=NamedSharding(self.mesh, P()))
            piece = jax.ShapeDtypeStruct(
                steps + shape[j_axis:], value.dtype, sharding=value.sharding)
            return compiled_new_bytes(take.lower(value, counter).compile()) + int(call(piece, True))
        if isinstance(plan, tuple) and plan[0] == "sharded_strip":
            _, k, strip_rows, lead, file_axes = plan
            source = _spec_axes(value.sharding.spec, len(shape))
            p_pres = math.prod(int(self.mesh.shape[a]) for a in source[k])
            ml = shape[k] // p_pres
            lead_axis = max((a for a in range(k) if int(valid[a]) > 1), default=None)
            steps = tuple(lead if a == lead_axis else 1 for a in range(k))
            schedule = _sharded_strip_schedule(k, valid, steps, ml, strip_rows)
            take = _sharded_strip_take(
                self.mesh, shape, value.dtype, k, steps, strip_rows,
                value.sharding.spec, file_axes, schedule)
            counter = jax.ShapeDtypeStruct((), jnp.int32, sharding=NamedSharding(self.mesh, P()))
            file_sh = NamedSharding(
                self.mesh, P(*([None] * k), file_axes, *([None] * (len(shape) - k - 1))))
            piece = jax.ShapeDtypeStruct(
                steps + (strip_rows,) + shape[k + 1:], value.dtype, sharding=file_sh)
            return compiled_new_bytes(take.lower(value, counter).compile()) + int(call(piece, True))
        return _file_order_piece_bytes(value, valid, plan, self.mesh,
                                       lambda piece: call(piece, True))

    def write_slab(
        self,
        name: str,
        A,
        *,
        offset: Sequence[int] | None = None,
        global_shape: Sequence[int] | None = None,
        valid_shape: Sequence[int] | None = None,
        dtype=None,
        require_finite: bool = False,
    ) -> None:
        from .commit_state import COMMIT_STATE
        host_in = None
        if not isinstance(A, jax.Array):
            host = np.asarray(A)
            canonical = jax.dtypes.canonicalize_dtype(host.dtype)
            if host.dtype != canonical:
                host = host.astype(canonical)
            if (name != COMMIT_STATE and self.mode in ("w", "a")
                    and name not in self._phdf5_written_names
                    and int(host.nbytes) <= _DEFERRED_REPL_WRITE_BYTES
                    and self._deferred_slab_bytes + int(host.nbytes) <= _DEFERRED_REPL_WRITE_TOTAL):
                host_in = host
            else:
                A = device_put_process_local(host, _replicated_sharding(self.mesh, host.ndim))

        if host_in is not None:
            val_dtype = host_in.dtype
            val_shape = host_in.shape
            val_sharding = _replicated_sharding(self.mesh, host_in.ndim)
        else:
            if (not isinstance(A.sharding, NamedSharding)
                    or A.sharding.mesh is not self.mesh):
                A = _onto_handle_mesh(A, self.mesh, name)
            val_dtype = A.dtype
            val_shape = A.shape
            val_sharding = A.sharding

        def _auto_create(ds_shape):
            self._drain_pending()
            with _journal.op_scope("create", self.path, stack=_J_FFI,
                                   ds=name,
                                   cnt=tuple(int(s) for s in ds_shape),
                                   mode=self.mode, handle=self.fh):
                ds_id = self._loader.phdf5_ensure_dataset(
                    self.fh, name, tuple(int(s) for s in ds_shape),
                    str(jnp.dtype(val_dtype).name),
                )
            self._ds_ids[name] = ds_id
            self._remember_geom(name, ds_shape, val_dtype)

        off, _slab_shape, ds_shape, vshape, mesh_shape = self._resolve_write_geometry(
            name, slab_shape=val_shape, offset=offset, global_shape=global_shape,
            valid_shape=valid_shape, create_fn=_auto_create, sharding=val_sharding)

        if host_in is not None:
            if math.prod(vshape) > 0:
                self._deferred_slab_writes.append(
                    (name, off, vshape, _snapshot_deferred_value(host_in), bool(require_finite)))
                self._deferred_slab_bytes += int(host_in.nbytes)
                self._deferred_slab_names.add(name)
            return

        if (isinstance(A.sharding, NamedSharding) and A.sharding.is_fully_replicated
                and name != COMMIT_STATE and self.mode in ("w", "a")
                and name not in self._phdf5_written_names
                and int(A.nbytes) <= _DEFERRED_REPL_WRITE_BYTES
                and self._deferred_slab_bytes + int(A.nbytes) <= _DEFERRED_REPL_WRITE_TOTAL):
            if math.prod(vshape) > 0:
                # Snapshot an owned device copy (no host sync) so callers may
                # immediately call ``A.delete()`` before ``io.close()`` (e.g.
                # ``gw_output.py`` freeing ``W_full`` after ``_stream_write_w0_slab``
                # at P=1 where ``W_full`` is fully replicated).
                self._deferred_slab_writes.append(
                    (name, off, vshape, _snapshot_deferred_value(A), bool(require_finite)))
                self._deferred_slab_bytes += int(A.nbytes)
                self._deferred_slab_names.add(name)
            return

        if name in self._deferred_slab_names:
            self._flush_deferred_for(name)
        self._phdf5_written_names.add(name)

        plan = _write_route(A.shape, vshape, A.sharding.spec,
                            jnp.dtype(A.dtype).itemsize, self.mesh, ds_shape,
                            stripe_layout=getattr(self, "_stripe_layout", None))
        if plan is None:
            self._dispatch_write(name, A, off, vshape, ds_shape, mesh_shape,
                                 independent=False, require_finite=require_finite)
            return
        if plan == "as-is":
            self._dispatch_write(name, A, off, vshape, ds_shape, mesh_shape,
                                 independent=True, require_finite=require_finite)
            return
        if isinstance(plan, tuple) and plan[0] == "lead_as_is":
            for piece, p_off, p_valid in _lead_as_is_pieces(A, off, vshape, plan, self.mesh):
                self._dispatch_write(name, piece, p_off, p_valid, ds_shape,
                                     mesh_shape, independent=True,
                                     require_finite=require_finite)
            return
        if isinstance(plan, tuple) and plan[0] == "sharded_strip":
            for piece, p_off, p_valid in _sharded_strip_pieces(A, off, vshape, plan, self.mesh):
                self._dispatch_write(name, piece, p_off, p_valid, ds_shape,
                                     mesh_shape, independent=True,
                                     require_finite=require_finite)
            return
        for piece, p_off, p_valid in _file_order_pieces(A, off, vshape, plan,
                                                        self.mesh):
            self._dispatch_write(name, piece, p_off, p_valid, ds_shape,
                                 mesh_shape, independent=True,
                                 require_finite=require_finite)

    def _dispatch_write(self, name, A, off, vshape, gshape, mesh_shape, *,
                        independent, require_finite=False):
        """Queue one collective write call of ``A`` (already on this mesh)."""
        axis_count_per_dim, axis_flat = _sharding_to_axis_info(
            A.sharding, A.ndim)
        _validate_block_divisible(
            op="write_slab", name=name, shape=tuple(int(s) for s in A.shape),
            axis_count_per_dim=axis_count_per_dim,
            axis_flat=axis_flat, mesh_shape=mesh_shape)
        if debug_print_enabled():
            local_shapes = [tuple(s.data.shape) for s in A.addressable_shards]
            log.debug(
                f"[ffi-debug proc={jax.process_index()}] "
                f"name={name} shape={tuple(A.shape)} dtype={A.dtype} "
                f"spec={getattr(A.sharding, 'spec', None)} "
                f"offset={off} valid_shape={vshape} gshape={gshape} "
                f"independent={independent} local_shapes={local_shapes}")


        ds_id = self._ds_ids.get(name)
        if ds_id is None:
            self._drain_pending()
            _, ds_dtype = self._dataset_geom(name)
            with _journal.op_scope("create", self.path, stack=_J_FFI,
                                   ds=name,
                                   cnt=tuple(int(s) for s in gshape),
                                   mode=self.mode, handle=self.fh):
                ds_id = self._loader.phdf5_ensure_dataset(
                    self.fh, name, tuple(int(s) for s in gshape),
                    str(jnp.dtype(ds_dtype).name),
                )
            self._ds_ids[name] = ds_id
        ctx_handle = self.fh
        in_specs = A.sharding.spec  # PartitionSpec

        # Module-level lru_cache shared across all _FfiBackend instances.
        # Keys on the FFI signature (mesh / sharding / geometry) ONLY:
        # ctx_handle, ds_id, offset and valid_shape are all RUNTIME args,
        # so one compile serves every chunk, dataset, file and process.
        sm = _get_write_sm(
            self.mesh, in_specs,
            mesh_shape=mesh_shape,
            axis_count_per_dim=axis_count_per_dim,
            axis_flat=axis_flat,
            independent=bool(independent),
        )

        # Handler ABI 7: no control operands.  The control
        # {ctx, ds_id, offset[ndim], valid_shape[ndim]} is posted under the
        # address of this rank's shard of ``A`` right before the call, on the
        # thread that makes it, and the handler takes it by the address of the
        # operand it is handed (cpp/phdf5/ctx.h POSTED CONTROL).  The worker
        # runs one write at a time and waits on each, so one buffer never has
        # two writes in flight.  The address query is on the worker too: on
        # the CPU client it waits for A's producer to start (pointer study).
        control = (ctx_handle, ds_id, *(int(v) for v in off), *(int(v) for v in vshape))
        if require_finite:
            # The writer checks the bytes it already holds (ctx.h
            # kWriteFlagRequireFinite): no reduction, no D2H read here.
            control += (_WRITE_REQUIRE_FINITE,)
        kind = "write_independent" if independent else "write"
        platform = self._platform()
        if math.prod(int(s) for s in A.shape) == 0:
            # Nothing to write on any rank (the global shape is the same everywhere).
            def _task():
                return None
        # COMPILE ON THE CALLING THREAD, dispatch on the worker.  The worker
        # used to take the jit's first-call compile, so where that compile
        # fell in the process's compile sequence depended on thread timing
        # against the main thread's next compile; the cross-rank compile
        # agreement (common.jax_compile_cache) then saw ranks present
        # ``jit__per_rank`` and the main thread's module in different orders
        # and refused (bispinor_debug at P4 under pytest,
        # lx-Xg4-100442-970539-2773).  Compiling here puts it at a fixed
        # point in program order on every rank.
        else:
            call = _compiled_write(sm, A)

            def _task():
                tok = _posted(platform, _local_address(A), kind, control, lambda: call(A))
                tok.block_until_ready()

        self._queued_bytes += int(A.nbytes)
        self._writes_submitted += 1
        self._dispatcher.submit(_task)

    # ------------------------------------------------------------------
    # FFI read padding contract: output ``shape`` is equal-block
    # sharded; C++ reads only ``valid_shape`` and zero-fills the rest.
    def read_slab(
        self,
        name: str,
        *,
        shape: Sequence[int] | None = None,
        dtype=None,
        offset: Sequence[int] | None = None,
        valid_shape: Sequence[int] | None = None,
        mesh: Mesh | None = None,
        partition_spec: P | None = None,
        as_numpy: bool = False,
    ) -> jax.Array:
        mesh = mesh or self.mesh
        # Unconditional drain before read: enforces read-after-write order,
        # protects shared ctx pinned buffer, and prevents HDF5/MPI-IO thread interleave.
        self._drain_for_read()
        (ds_shape, dtype, off, read_shape, vshape, partition_spec, sharding,
         axis_count_per_dim, axis_flat, mesh_shape) = self._prepare_read_slab(
            name, shape=shape, dtype=dtype, offset=offset,
            valid_shape=valid_shape, mesh=mesh, partition_spec=partition_spec)

        _dtype = jnp.dtype(dtype)
        is_replicated = all(a is None for a in _spec_axes(partition_spec, len(read_shape)))
        ds_bytes = math.prod(int(s) for s in ds_shape) * _dtype.itemsize
        if (is_replicated and ds_bytes <= _REPL_READ_WHOLE_BYTES
                and self._loader.has_phdf5_metadata_api(self._platform())):
            return self._read_replicated_via_whole(
                name, ds_shape, _dtype, off, read_shape, vshape, sharding,
                as_numpy=as_numpy)

        if name in getattr(self, "_deferred_slab_names", ()):
            self._flush_deferred_for(name)
            self._drain_for_read()

        plan = _file_order_read_plan(
            read_shape, vshape, partition_spec, _dtype.itemsize, mesh, ds_shape,
            stripe_layout=getattr(self, "_stripe_layout", None))
        if plan is not None:
            return self._read_file_rows(name, read_shape, dtype, off, vshape,
                                        mesh, partition_spec, plan)

        # Per-rank output shape: divide by the product of the mesh
        # sizes of all axes sharding that dim.
        local_shape = _local_block_shape(read_shape, axis_count_per_dim,
                                         axis_flat, mesh_shape)
        out_struct = jax.ShapeDtypeStruct(local_shape, _dtype)

        ds_id = self._ds_id(name, readonly=True)
        ctx_handle = self.fh

        # Module-level lru_cache shared across all _FfiBackend instances.
        # ctx_handle / ds_id are runtime args, not part of the key.
        sm = _get_read_sm(
            mesh, partition_spec,
            mesh_shape=mesh_shape,
            axis_count_per_dim=axis_count_per_dim,
            axis_flat=axis_flat,
            out_struct=out_struct,
        )

        _global_bytes = int(np.prod(read_shape, dtype=np.int64)) * _dtype.itemsize
        _local_bytes = int(np.prod(local_shape, dtype=np.int64)) * _dtype.itemsize
        if _global_bytes == 0:
            return _zeros_on_sharding(read_shape, _dtype, sharding)
        # Handler ABI 7: the destination is allocated here and donated; the
        # control is posted under its address (no control operands).
        dst, = _get_destinations(mesh, (partition_spec,), (tuple(read_shape),), (_dtype,))()
        with _large_read_progress(
                self.path, name, global_bytes=_global_bytes,
                local_bytes=_local_bytes) as watch:
            result, done = _posted(self._platform(), _local_address(dst), "read",
                                   (ctx_handle, ds_id, *off, *vshape), lambda: sm(dst))
            watch(done)
        # No wait here: the read handler runs on the XLA thread after this returns, and
        # the next HDF5 entry point of ANY handle waits for it (_CollectiveLane, as the
        # union reads), which closes the three hazards the entry drain above names
        # (read-after-write, the shared pinned buffer, two threads in HDF5).  The lane
        # holds only the 1-element ``done`` token (never the multi-GB ``result``).
        _LANE.track_read(self._dispatcher, done)
        return result

    def _read_file_rows(self, name, shape, dtype, off, vshape, mesh, spec, plan):
        """Existing read handler on compact file rows, bounded on both hosts.

        No recursive public read: geometry/transaction admission happened at
        the caller, and each native dispatch uses its already owned handle.
        """
        if isinstance(plan, tuple) and plan[0] == "lead_as_is":
            return self._read_lead_as_is(name, shape, dtype, off, vshape, mesh, spec, plan)
        if isinstance(plan, tuple) and plan[0] == "sharded_strip":
            return self._read_sharded_strips(name, shape, dtype, off, vshape, mesh, spec, plan)
        k, rows, lead = plan
        p, n = int(mesh.size), len(shape)
        whole = _spec_axes(spec, n)[k] is not None
        clamp_k = (not whole) and int(vshape[k]) >= int(rows)
        lead_axis = max((a for a in range(k) if vshape[a] > 1), default=None)
        steps = [lead if a == lead_axis else 1 for a in range(k)]
        file_spec = P(*([None] * k), tuple(mesh.axis_names),
                      *([None] * (n - k - 1)))
        sh = NamedSharding(mesh, file_spec)
        counts, flat = _sharding_to_axis_info(sh, n)
        mesh_shape = tuple(mesh.shape[a] for a in mesh.axis_names)
        ctl = (self.fh, self._ds_id(name, readonly=True))
        platform = self._platform()
        # Computed zeros (no fill value passed as a jit argument).
        result, = _get_destinations(mesh, (spec,), (tuple(int(s) for s in shape),),
                                    (jnp.dtype(dtype),))()
        schedule = _piece_schedule(k, vshape, steps, rows, clamp_k=clamp_k)
        j = _piece_counter(mesh)
        with _large_read_progress(self.path, name,
                global_bytes=math.prod(shape) * jnp.dtype(dtype).itemsize,
                local_bytes=math.prod(shape) * jnp.dtype(dtype).itemsize // p) as watch:
            last_done = None
            prev_done = None
            for idx in itertools.product(*(range(0, vshape[a], steps[a]) for a in range(k))):
                idx = tuple(min(i, vshape[a] - steps[a]) for a, i in enumerate(idx))
                for c0 in range(0, vshape[k], rows):
                    if clamp_k:
                        c0_eff = min(c0, vshape[k] - rows)
                        real = rows
                    else:
                        c0_eff = c0
                        real = min(rows, vshape[k] - c0)
                    height = int(shape[k]) if whole else -(-real // p) * p
                    compact = tuple(steps) + (height,) + tuple(vshape[k + 1:])
                    carrier = tuple(steps) + (height,) + tuple(shape[k + 1:])
                    local = list(compact); local[k] //= p
                    read = _get_read_sm(mesh, file_spec, mesh_shape=mesh_shape,
                        axis_count_per_dim=counts, axis_flat=flat,
                        out_struct=jax.ShapeDtypeStruct(tuple(local), jnp.dtype(dtype)))
                    p_off = tuple(off[a] + idx[a] for a in range(k)) + (off[k] + c0_eff,) + tuple(off[k + 1:])
                    valid = tuple(steps) + (real,) + tuple(vshape[k + 1:])
                    if prev_done is not None:
                        # The next piece's ReadImpl rewrites ctx->read_buf at
                        # launch: wait only for the previous H2D completion token, not
                        # the downstream all_to_all/insert, so exchange overlaps
                        # with the next piece's H5Dread.
                        prev_done.block_until_ready()
                    dst, = _get_destinations(mesh, (file_spec,), (tuple(compact),),
                                             (jnp.dtype(dtype),))()
                    piece, piece_done = _posted(platform, _local_address(dst), "read",
                                                (*ctl, *p_off, *valid), lambda: read(dst))
                    insert = _file_order_read_insert(mesh, shape, jnp.dtype(dtype),
                        spec, k, compact, carrier, real, schedule)
                    result, j = insert(result, piece, j)
                    prev_done = piece_done
                    last_done = piece_done
            if last_done is not None:
                watch(last_done)
        if last_done is not None:
            _LANE.track_read(self._dispatcher, last_done)
        return result

    def _read_lead_as_is(self, name, shape, dtype, off, vshape, mesh, spec, plan):
        """Leading-axis chunked 1D ``as-is`` read (0 collectives, never divided by ``p_pres``)."""
        _, j_axis, lead_or_steps = plan
        p, n = int(mesh.size), len(shape)
        np_dt = jnp.dtype(dtype)
        steps = _lead_as_is_steps(j_axis, vshape, lead_or_steps)
        sh = NamedSharding(mesh, spec)
        counts, flat = _sharding_to_axis_info(sh, n)
        mesh_shape = tuple(int(mesh.shape[a]) for a in mesh.axis_names)
        ctl = (self.fh, self._ds_id(name, readonly=True))
        platform = self._platform()
        result, = _get_destinations(mesh, (spec,), (tuple(int(s) for s in shape),), (np_dt,))()
        schedule = _piece_schedule(j_axis, vshape, steps, int(shape[j_axis]), clamp_k=False)
        insert = _lead_as_is_insert(mesh, tuple(int(s) for s in shape), np_dt, j_axis, spec, schedule)
        piece_shape = steps + tuple(int(s) for s in shape[j_axis:])
        local_piece = _local_block_shape(piece_shape, counts, flat, mesh_shape)
        read = _get_read_sm(
            mesh, spec, mesh_shape=mesh_shape,
            axis_count_per_dim=counts, axis_flat=flat,
            out_struct=jax.ShapeDtypeStruct(local_piece, np_dt),
        )
        counter = _piece_counter(mesh)
        with _large_read_progress(
            self.path, name,
            global_bytes=math.prod(int(s) for s in shape) * np_dt.itemsize,
            local_bytes=math.prod(int(s) for s in shape) * np_dt.itemsize // p,
        ) as watch:
            last_done = None
            prev_done = None
            for idx in itertools.product(*(range(0, int(vshape[a]), steps[a]) for a in range(j_axis))):
                idx_eff = tuple(min(i, int(vshape[a]) - steps[a]) for a, i in enumerate(idx))
                p_off = (
                    tuple(int(off[a]) + idx_eff[a] for a in range(j_axis))
                    + tuple(int(o) for o in off[j_axis:])
                )
                p_valid = steps + tuple(int(v) for v in vshape[j_axis:])
                if prev_done is not None:
                    prev_done.block_until_ready()
                dst, = _get_destinations(mesh, (spec,), (piece_shape,), (np_dt,))()
                piece, piece_done = _posted(
                    platform, _local_address(dst), "read",
                    (*ctl, *p_off, *p_valid), lambda: read(dst))
                result, counter = insert(result, piece, counter)
                prev_done = piece_done
                last_done = piece_done
            if last_done is not None:
                watch(last_done)
        if last_done is not None:
            _LANE.track_read(self._dispatcher, last_done)
        return result

    def _read_sharded_strips(self, name, shape, dtype, off, vshape, mesh, spec, plan):
        """Adaptive strip-chunked read (<= 256 MiB/rank) with exact 1.00x inverse exchange."""
        _, k, strip_rows, lead, file_axes = plan
        p, n = int(mesh.size), len(shape)
        np_dt = jnp.dtype(dtype)
        shape_t = tuple(int(s) for s in shape)
        source = _spec_axes(spec, n)
        present = source[k]
        p_pres = math.prod(int(mesh.shape[a]) for a in present)
        ml = shape_t[k] // p_pres
        lead_axis = max((a for a in range(k) if int(vshape[a]) > 1), default=None)
        steps = tuple(lead if a == lead_axis else 1 for a in range(k))
        file_spec = P(*([None] * k), file_axes, *([None] * (n - k - 1)))
        file_sh = NamedSharding(mesh, file_spec)
        counts, flat = _sharding_to_axis_info(file_sh, n)
        mesh_shape = tuple(int(mesh.shape[a]) for a in mesh.axis_names)
        ctl = (self.fh, self._ds_id(name, readonly=True))
        platform = self._platform()
        result, = _get_destinations(mesh, (spec,), (shape_t,), (np_dt,))()
        schedule = _sharded_strip_schedule(k, vshape, steps, ml, strip_rows)
        compact_tail = tuple(int(v) for v in vshape[k + 1:])
        compact = steps + (int(strip_rows),) + compact_tail
        local = list(compact)
        local[k] //= p
        read = _get_read_sm(
            mesh, file_spec, mesh_shape=mesh_shape,
            axis_count_per_dim=counts, axis_flat=flat,
            out_struct=jax.ShapeDtypeStruct(tuple(local), np_dt),
        )
        insert = _sharded_strip_insert(
            mesh, shape_t, np_dt, spec, k, steps, strip_rows,
            compact_tail, file_axes, schedule,
        )
        counter = _piece_counter(mesh)
        with _large_read_progress(
            self.path, name,
            global_bytes=math.prod(shape_t) * np_dt.itemsize,
            local_bytes=math.prod(shape_t) * np_dt.itemsize // p,
        ) as watch:
            last_done = None
            prev_done = None
            for idx in itertools.product(*(range(0, int(vshape[a]), steps[a]) for a in range(k))):
                idx_eff = tuple(min(i, int(vshape[a]) - steps[a]) for a, i in enumerate(idx))
                for l0 in range(0, ml, strip_rows):
                    l0_eff = min(l0, ml - strip_rows)
                    pieces = []
                    for src_p in range(p_pres):
                        g0 = src_p * ml + l0_eff
                        valid_k = max(0, min(strip_rows, int(vshape[k]) - g0))
                        dst, = _get_destinations(mesh, (file_spec,), (compact,), (np_dt,))()
                        if valid_k <= 0:
                            pieces.append(dst)
                            continue
                        p_off = (
                            tuple(int(off[a]) + idx_eff[a] for a in range(k))
                            + (int(off[k]) + g0,)
                            + tuple(int(o) for o in off[k + 1:])
                        )
                        p_valid = steps + (valid_k,) + compact_tail
                        if prev_done is not None:
                            prev_done.block_until_ready()
                        piece, piece_done = _posted(
                            platform, _local_address(dst), "read",
                            (*ctl, *p_off, *p_valid), lambda: read(dst))
                        pieces.append(piece)
                        prev_done = piece_done
                        last_done = piece_done
                    result, counter = insert(result, tuple(pieces), counter)
            if last_done is not None:
                watch(last_done)
        if last_done is not None:
            _LANE.track_read(self._dispatcher, last_done)
        return result

    # ------------------------------------------------------------------
    # N datasets, ONE handler and ONE collective H5Dread_multi.  Same padding
    # contract as read_slab per request; see SlabIO.read_multi.
    def read_multi(self, requests, *, partition_spec: P, mesh: Mesh | None = None) -> list:
        from ffi.common import ffi_loader
        from ffi.io import _TARGET_READ_MULTI

        mesh = mesh or self.mesh
        # The read_slab drain, once for the whole list (same three hazards).
        self._drain_for_read()
        requests = list(requests)
        if not requests:
            return []
        usable, why = ffi_loader.probe_target(_TARGET_READ_MULTI, self._platform())
        if not usable:
            raise RuntimeError(
                f"GATE slab_io_read_multi: got: {why}; want: the {_TARGET_READ_MULTI} "
                f"handler (PhdfReadMulti, HDF5 >= 1.14 H5Dread_multi) in this leg's "
                f"library; fix: rebuild the leg (config/<site>/build_ffi_*.sh).")
        sharding = NamedSharding(mesh, partition_spec)
        ndim = len(tuple(requests[0]["shape"]))
        is_replicated = all(a is None for a in _spec_axes(partition_spec, ndim))
        can_read_whole = (is_replicated
                          and self._loader.has_phdf5_metadata_api(self._platform()))
        axis_count_per_dim, axis_flat = _sharding_to_axis_info(sharding, ndim)
        mesh_shape = tuple(mesh.shape[ax] for ax in mesh.axis_names)
        out, batch, rows, global_shape = [None] * len(requests), [], [], {}
        need_flush = set()
        for i, req in enumerate(requests):
            name = req["name"]
            ds_shape, ds_dtype = self._dataset_geom(name)
            dtype = jnp.dtype(req.get("dtype") or ds_dtype)
            off, read_shape, _ = _normalize_slab_request(
                op="read_multi", name=name, offset=req.get("offset"),
                slab_shape=req["shape"], global_shape=None, check_bounds=False)
            if len(read_shape) != ndim:
                raise ValueError(
                    f"read_multi: request {i} ({name!r}) is {len(read_shape)}-D; one "
                    f"call shares one {ndim}-D partition_spec")
            vshape = _normalize_valid_shape(
                op="read_multi", name=name, valid_shape=req.get("valid_shape"),
                slab_shape=read_shape, offset=off, ds_shape=ds_shape)
            _validate_block_divisible(
                op="read_multi", name=name, shape=read_shape,
                axis_count_per_dim=axis_count_per_dim, axis_flat=axis_flat,
                mesh_shape=mesh_shape)
            ds_bytes = math.prod(int(s) for s in ds_shape) * dtype.itemsize
            if can_read_whole and ds_bytes <= _REPL_READ_WHOLE_BYTES:
                out[i] = self._read_replicated_via_whole(
                    name, ds_shape, dtype, off, read_shape, vshape, sharding)
                continue
            if name in getattr(self, "_deferred_slab_names", ()):
                need_flush.add(name)
            plan = _file_order_read_plan(
                read_shape, vshape, partition_spec, dtype.itemsize, mesh, ds_shape,
                stripe_layout=getattr(self, "_stripe_layout", None))
            if plan is not None:
                # read_slab's own route for this request: bounded file rows of
                # a large fully distributed payload (synchronous, the same bytes).
                rows.append((i, name, read_shape, dtype, off, vshape, plan))
            elif math.prod(read_shape) == 0:
                out[i] = _zeros_on_sharding(read_shape, dtype, sharding)
            else:
                global_shape[i] = tuple(int(s) for s in read_shape)
                batch.append((i, name, off, vshape, jax.ShapeDtypeStruct(
                    _local_block_shape(read_shape, axis_count_per_dim, axis_flat,
                                       mesh_shape), dtype)))
        if need_flush:
            for name in sorted(need_flush):
                self._flush_deferred_for(name)
            self._drain_for_read()
        for i, name, read_shape, dtype, off, vshape, plan in rows:
            # Drain prior async read on this handle before starting another HDF5 read.
            self._drain_for_read()
            out[i] = self._read_file_rows(name, read_shape, dtype, off, vshape,
                                          mesh, partition_spec, plan)
        aliases, waves = _disjoint_waves(batch)
        platform = self._platform() if waves else None
        for wave in waves:
            # Never overlap consecutive async read_multi waves or rows + wave on one handle.
            self._drain_for_read()
            ds_ids = [self._ds_id(name, readonly=True) for _, name, _, _, _ in wave]
            # Handler ABI 7: the N destinations come from ONE allocation
            # dispatch and are donated; the control table is posted under the
            # first one's address, with every destination's address in it.
            dsts = _get_destinations(
                mesh, (partition_spec,) * len(wave),
                tuple(global_shape[i] for i, *_ in wave),
                tuple(st.dtype for *_, st in wave))()
            addresses = [_local_address(d) for d in dsts]
            control = (self.fh, len(wave), *ds_ids,
                       *(int(v) for _, _, o, _, _ in wave for v in o),
                       *(int(v) for _, _, _, vs, _ in wave for v in vs),
                       *addresses)
            sm = _get_read_multi_sm(
                mesh, partition_spec, mesh_shape=mesh_shape,
                axis_count_per_dim=axis_count_per_dim, axis_flat=axis_flat,
                out_structs=tuple(st for *_, st in wave))
            *values, done = _posted(platform, addresses[0], "read_multi", control,
                                    lambda: sm(*dsts))
            # No block_until_ready: the handler runs in program order on the
            # XLA thread, and the next HDF5 entry point of any handle (or this
            # handle's close) waits for ``done`` (_CollectiveLane).
            _LANE.track_read(self._dispatcher, done)
            for (i, *_), value in zip(wave, values):
                out[i] = value
        for i, j in aliases:
            out[i] = out[j]          # an identical request: the same immutable value
        return out

    # ------------------------------------------------------------------
    # n windows, ONE H5Dread.  Same padding contract as read_slab, one
    # valid extent per window; see SlabIO.read_slabs for the measurement
    # that put this behind one entry point instead of folding it into n read_slab
    # calls.
    def read_slabs(
        self,
        name: str,
        *,
        shape: Sequence[int],
        offsets,
        valid_shapes,
        partition_spec: P,
        window_axis: int,
        dtype=None,
        mesh: Mesh | None = None,
    ) -> jax.Array:
        from ffi.io import read_kchunk_union_sharded

        mesh = mesh or self.mesh
        if name in getattr(self, "_deferred_slab_names", ()):
            self._flush_deferred_for(name)
        self._drain_for_read()
        (ds_shape, dtype, slab_shape, offsets_t, valid_t,
         axis_count_per_dim, axis_flat, mesh_shape, _divs,
         per_rank_shape) = self._prepare_read_slabs(
            name, shape=shape, offsets=offsets, valid_shapes=valid_shapes,
            partition_spec=partition_spec, dtype=dtype, mesh=mesh,
            window_axis=int(window_axis))
        me = _mesh_position(mesh)
        counts_local = _derive_window_counts(
            per_rank_shape=per_rank_shape,
            rank_offsets=_rank_block_offset(
                rank=me,
                per_rank_shape=per_rank_shape,
                axis_count_per_dim=axis_count_per_dim,
                axis_flat=axis_flat, mesh_shape=mesh_shape)[None, :],
            valid_shapes=valid_t)

        # Handler ABI 7: neither table is placed.  The offsets and THIS rank's
        # own rows of the counts table are posted under the destination's
        # address (cpp/phdf5/ctx.h POSTED CONTROL); the destination is
        # allocated here and donated, as read_slab's.
        from ffi.io import _insert_at
        n_win = int(offsets_t.shape[0])
        out_shape = tuple(_insert_at(list(slab_shape), int(window_axis), n_win))
        out_spec = P(*_insert_at(list(partition_spec), int(window_axis), None))
        dst, = _get_destinations(mesh, (out_spec,), (out_shape,), (jnp.dtype(dtype),))()

        reader = read_kchunk_union_sharded(
            self.fh, name,
            n_kchunk=n_win,
            kchunk_axis=int(window_axis),
            file_global_shape=ds_shape,
            per_rank_file_shape=per_rank_shape,
            dtype=dtype,
            mesh=mesh,
            file_partition_spec=partition_spec,
        )
        # No ``block_until_ready`` here, unlike read_slab: the union handler
        # returns an async ``ffi::Future`` and the caller's next op is what
        # sequences it (measured ~1% end-to-end, read_ffi.cc:819-829).
        # Blocking would be a behaviour change dressed as symmetry.
        result, done = reader(dst, offsets_t, counts_local)
        # The read runs on this file's native worker thread; another
        # handle's next HDF5 call waits for it (_CollectiveLane).
        _LANE.track_read(self._dispatcher, done)
        return result

    # ------------------------------------------------------------------
    def close(self, *, publish_metadata: bool = True, commit: bool = True):
        if not self.fh:
            return
        native_timing = None
        # Drain pending writes on the Python worker thread, then stop
        # the worker, THEN close the MPI-IO handle.  Order matters:
        # close_ctx() in C++ also drains its own task queue, but an
        # in-flight Python-side jit dispatch could still be holding a
        # reference to ctx_handle when we call close_file below.
        #
        # The drain can take minutes for multi-GB writes (N collective
        # MPI-IO calls serialised through one writer thread per ctx).
        # Print per-stage timings on rank 0 so a long drain doesn't
        # look like a hang.
        import time as _time
        _rank0 = (jax.process_index() == 0)
        _log_level = _close_log_level() if _rank0 else 0
        _verbose = _log_level >= 2
        _pending = self._dispatcher.pending
        if _log_level and _pending:
            log.debug(f"  [SlabIO.close] draining {_pending} pending writes "
                      f"for {os.path.basename(self.path)} …")
        # ── A rank must not skip a collective because of its OWN error ──
        # decisions.md 2026-08-04.  A writer error is sticky on the
        # dispatcher and nothing raised it earlier: this rank has issued
        # every collective its peers did.  Record it, complete the teardown
        # every rank is inside, then agree on it (``agree_io_error`` below)
        # so every rank raises the same message.
        _ctx_error: BaseException | None = getattr(self, "_context_error", None)
        if (_ctx_error is not None and sys.exc_info()[1] is not None and jax.process_count() > 1
                and not all_ranks_unwind(path=self.path, stage="SlabIO.unwind")):
            # An exception is unwinding this rank and not all others: the queued transfers and
            # H5Fclose are collective, so the handle is given up.  The file stays uncommitted,
            # and the process ends (runtime's fail-fast hook).
            log.warning(f"[SlabIO.close rank={jax.process_index()}] {self.path} is given up without "
                        f"a collective close: {type(_ctx_error).__name__} is unwinding this rank.")
            self.fh = 0
            return None
        _worker_error: BaseException | None = _ctx_error
        _drained_bytes = 0
        _t0 = _time.perf_counter()
        try:
            _drained_bytes = self._drain_pending()
        except BaseException as exc:                          # noqa: BLE001
            _worker_error = exc
        _t_drain = _time.perf_counter() - _t0
        if _verbose:
            # The size and the rate belong HERE and only here.  A caller
            # timing its own write_slab() is timing the enqueue, so the
            # rate it can compute is a fiction of the queue depth; this
            # is the first point at which the bytes are on disk.
            _moved = (f"{_drained_bytes / 1e9:.2f} GB at "
                      f"{_drained_bytes / 1e6 / max(_t_drain, 1e-9):.0f} MB/s"
                      if _drained_bytes else "no queued data")
            log.debug(f"  [SlabIO.close] Python dispatch drained in "
                      f"{_t_drain:.1f} s ({_moved}); joining writer thread")
        _t0 = _time.perf_counter()
        try:
            self._dispatcher.close()            # nothing of this handle left queued
        except BaseException as exc:                          # noqa: BLE001
            if _worker_error is None:
                _worker_error = exc
        if _worker_error is None:
            _worker_error = self._dispatcher.error
        _t_join = _time.perf_counter() - _t0
        if _worker_error is not None:
            log.warning(f"[SlabIO.close rank={jax.process_index()}] write worker "
                        f"raised {type(_worker_error).__name__}: {_worker_error} — "
                        f"completing the collective teardown before re-raising.",
                        extra=log_message("slabio_write_worker_error"))
        if self.fh:
            if _verbose:
                log.debug(f"  [SlabIO.close] writer thread joined in "
                          f"{_t_join:.1f} s; calling H5Fclose collectively")
            _t0 = _time.perf_counter()
            # ISSUE-TIME, and this is the one that matters most: S1 is a
            # SIGSEGV that lands in the writer-thread join inside this
            # very call.  A journal whose last line is this one names the
            # ctx handle that died (SLAB_IO_ROOT_CAUSE_AUDIT.md §A/S1).
            try:
                with _journal.op_scope("close", self.path, stack=_J_FFI,
                                       mode=self.mode, handle=self.fh):
                    if self._timing_enabled:
                        native_timing = self._close_file(self.fh, timing=True)
                    else:
                        self._close_file(self.fh)
            except BaseException as exc:
                if _worker_error is None:
                    _worker_error = exc
            finally:
                self.fh = 0
            _t_close = _time.perf_counter() - _t0
            if _verbose:
                log.debug(f"  [SlabIO.close] H5Fclose returned in "
                          f"{_t_close:.1f} s")
        else:
            _t_close = 0.0
        # RELEASE THE FFI CLAIM HERE, between H5Fclose and the rank-0
        # h5py reopen below — not at the end of the method.  The reopen
        # is the OTHER HDF5 library instance touching this same path, and
        # it is legal precisely because MPI-IO has already let go; a claim
        # still held across it would make this method refuse itself, and
        # correctly so.  Unconditional (not inside ``if self.fh``) so a
        # double close or a handle that never opened still releases.
        from .hdf5_owner import note_close
        if getattr(self, "_owner_token", None) is not None:
            note_close(self.path, self._owner_token)
            self._owner_token = None
        from common.collectives import agree_io_error

        # Phase 1: no process may materialize metadata or publish anything
        # until every process has completed data teardown successfully.
        attrs, ds_attrs = self._deferred_attrs, self._deferred_ds_attrs
        slab_writes = getattr(self, "_deferred_slab_writes", [])
        self._deferred_attrs, self._deferred_ds_attrs = [], []
        self._deferred_slab_writes = []
        self._deferred_slab_bytes = 0
        if hasattr(self, "_deferred_slab_names"):
            self._deferred_slab_names.clear()
        if self.mode == "r" and (attrs or ds_attrs or slab_writes) and _worker_error is None:
            _worker_error = RuntimeError(
                "SlabIO mode='r' acquired deferred write metadata; reopen "
                "the artifact with mode='a' before mutating it")
        try:
            agree_io_error(_worker_error, path=self.path, stage="SlabIO.data_close")
        except RuntimeError:
            if _ctx_error is None:
                raise
            return native_timing
        # A successful read has no metadata to publish and no completion bit
        # to mutate.  ``mode`` is replicated; rank-local deferred metadata is
        # first turned into the all-rank error above, so this branch cannot
        # make ranks take different collective sequences.
        if _ctx_error is not None or self.mode == "r" or not publish_metadata:
            return native_timing
        if commit or attrs or ds_attrs or slab_writes:
            _publish_metadata(self.path, attrs, ds_attrs, slab_writes, commit=commit)
        return native_timing
