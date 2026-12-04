"""FFI SlabIO backend — collective MPI-IO via ``ffi.io``.

THE transport.  Not a tier: the capability router, the sibling tiers
(``PHDF5_HOST``, ``H5PY_ALLGATHER``), the ``slab_io`` and ``use_ffi_io``
deck keys and the ``SlabIOBackend`` enum were all deleted in the
one-backend port.  :mod:`file_io.slab_io` has one path and it is this
one; if ``liblorrax_ffi*.so`` is missing or lacks the write symbol,
SlabIO REFUSES naming the library rather than moving the bytes some
other way.  Nothing falls back, because the thing it used to fall back
to gathered a global array onto one rank -- an OOM at the design
envelope, not a slow path.

PLATFORM-AGNOSTIC.  Nothing in this module is CUDA-specific: the
``jax.ffi.ffi_call`` sites name only the target string, and
``ffi_loader`` registers ``liblorrax_ffi.so``'s handlers under
platform="CUDA" and ``liblorrax_ffi_host.so``'s under platform="cpu"
against those same strings.  So this backend drives the GPU collective
write and (since workstream AE) the host one — on CPU the C++ side
skips the D2H staging entirely and H5Dwrite reads the XLA buffer in
place.  The capability probe for it lives in ``ffi_loader.has_phdf5_write``;
``gw_config._route_cpu_slab_io``, which used to consume that probe to
pick a tier, was deleted with the router.

Every operation derives per-rank hyperslab offsets from the sharding
spec of the JAX array being written (or a caller-provided one for
reads) plus a global-origin ``offset`` argument.  The C++ handler
un-ravels the rank id through ``mesh_shape`` and advances along every
sharded dim.  See ``ffi/cpp/phdf5/write_ffi.cc`` for the C++ side.
"""
from __future__ import annotations

import functools
import itertools
import math
import os
import threading
import time
from contextlib import contextmanager
from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax import shard_map
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from common.collectives import (barrier as _barrier, device_put_process_local,
                                device_put_process_local_cached,
                                device_put_process_tiles, gather_to_host)
from common.log import get_logger, message as log_message
from runtime import debug_print_enabled
from runtime.padding import authenticate_padded_axis, padded_axis

from . import h5_journal as _journal
from .commit_state import open_h5_settled

log = get_logger(__name__)

#: The two HDF5 library instances, spelled as ``file_io.hdf5_owner`` and
#: ``file_io.h5_journal`` spell them.  Every HDF5 call this module makes
#: is journaled AT ISSUE under one of them — the collective transport
#: under ``ffi``, the two serial-h5py metadata touches under ``h5py`` —
#: so the per-rank journal shows both libraries' traffic on one file in
#: one stream (SLAB_IO_ROOT_CAUSE_AUDIT.md §C).
_J_FFI = "ffi"
_J_H5PY = "h5py"


def _rank0() -> bool:
    return jax.process_index() == 0


# ``_barrier`` is ``common.collectives.barrier``.  It used to be a local
# copy whose whole body was ``try: sync_global_devices(tag); except
# Exception: pass`` — seven lines below an import of the very module that
# owns the correct one.  The swallow is the defect: every use of it here
# guards a WRITE ordering (the inode replacement before the collective
# open, the rank-0
# deferred-attr write before close), so a barrier that silently did
# nothing would let a rank read a file whose stripe layout or metadata
# the writer has not finished changing — a data defect that reports rc=0.
# ``collectives.barrier`` instead returns False for the legitimate
# single-process no-op and RAISES (after naming the barrier) when a real
# multi-process barrier fails.


# ---------------------------------------------------------------------------
# Lustre striping policy — ONE function, used by every writer
# ---------------------------------------------------------------------------
#
# THE MECHANISM.  Cray ROMIO picks its collective-buffering aggregator count
# as ``cb_nodes = min(striping_factor, nranks)`` unless cb_nodes is set
# explicitly (it is not — hand-set cb_nodes measured 30% slower, slab_io.md
# §Tuning).  So the stripe count IS the aggregator count.  A FIXED stripe
# count therefore pins the aggregator count forever, and every rank added
# past it is a rank that does not aggregate.  The old default of 16 was
# tuned on a payload that happened to run at 16 ranks, where 16 is also
# exactly ``nranks`` — the coincidence that made a constant look like a
# tuning.
#
# MEASURED (job 56389339 + 16/25-node steps, /pscratch, GiB/s aggregate
# write, phase-separated harness, since deleted):
#
#   ranks  payload      stripe=16 x 1M   stripe=nranks         gain
#      4     2.00 GiB      0.813            0.906  (4 x 1M)    +11%
#     16     8.00 GiB      3.152            3.152  (16 x 1M)     0%   [1]
#     64    32.00 GiB      5.189           10.630  (64 x 4M)   +105%
#     64   381.47 GiB      7.403           13.222  (64 x 4M)    +79%   [2]
#    100    50.00 GiB      7.872           15.216  (100 x 4M)   +93%
#
#   [1] at 16 ranks the two policies are the SAME configuration; the row is
#       the null control, not a win.
#   [2] the real envelope payload: V_qmunu, (nq=64, 20000, 20000) c128.
#       The old default leaves 44% of the write bandwidth on the floor.
#
# ``stripe=nranks`` won or tied at EVERY rank count measured.
#
# STRIPE UNIT.  1 MiB at <=16 ranks and 4 MiB at >=64 ranks are the two
# measured anchors (64 x 1M = 7.068 vs 64 x 4M = 10.630 at 64 ranks;
# 16 x 4M = 2.07 vs 16 x 1M = 2.93 at 16 ranks).  Between them the unit is
# the power of two NEAREST IN LOG2 to ``nranks/16`` MiB — a geometric ramp
# with no free parameters, anchored at both measured ends, rather than a
# step at 64 chosen for convenience.  It matters that it is not a step:
# a 32-rank run sits halfway between the anchors in exactly the sense that
# log2 measures, and the ladder cannot even test it (``resolve_mesh``
# requires a perfect-square device count, so 32 is not a legal geometry —
# the interpolation region 16 < n < 64 contains NO power-of-two rank count
# that is also a legal mesh).  A rule that cannot be measured at its
# midpoint should at least be the one the two endpoints imply.
#
# WHY THE UNIT MUST STAY <= 4 MiB.  The per-rank tile knee is 4 MiB
# (job 56389339, 16 ranks: tile/rank 0.06/0.25/1/4/16 MiB gave
# 0.126/0.609/1.779/3.165/3.551 GiB/s — flat above 4 MiB, a cliff below).
# At the envelope, ``V_qmunu`` at N_mu=20000 on 1024 ranks is ~6.1 MiB per
# rank per slab: only 1.5x above the knee.  A stripe unit larger than the
# per-rank tile starves aggregators, so 4 MiB is a ceiling, not a trend to
# extrapolate.
#
#: Clamp on the stripe count.  Lower bound: below 4 the file is on too few
#: OSTs to reach even 1 GiB/s (1 x 1M measured 0.61-0.75 GiB/s at every
#: rank count from 4 to 64 — a per-FILE single-OST ceiling that adding
#: ranks does not move).  Upper bound: see _STRIPE_COUNT_MAX.
_STRIPE_COUNT_MIN = 4
_STRIPE_COUNT_MAX = 128

_STRIPE_UNIT_MIN = 1 << 20
_STRIPE_UNIT_MAX = 4 << 20

# A multi-GiB read is operationally expensive enough that its physical inode
# layout belongs in the ordinary run record, not behind debug mode.  Bulk Bi's
# 48.1-GB one-stripe restart took 380 s at P=36 while the log was silent.
_LARGE_READ_LAYOUT_BYTES = 1 << 30
_READ_HEARTBEAT_SECONDS = 60.0
_READ_LAYOUT_ANNOUNCED: set[str] = set()


#: The boolean env grammar, ONE copy.  Mirrors the C++ writer's
#: ``env_flag`` (``ffi/cpp/phdf5/context.cc``) so the Python and C++ halves
#: of the phdf5 writer stay one grammar. This file once spelled the same
#: tuple inline three times; keeping one local copy avoids an uphill
#: L3 -> L1 import.
# ONE PARSER (2026-08-22).  These three used to be a local copy of the
# grammar, and the copy SWALLOWED: an unrecognised token resolved to False
# with nothing printed, so a typo in a knob name's VALUE turned a
# default-on knob off in silence.  ``runtime.env_flags`` (L3, no jax) owns
# the table and the once-per-value announcement now; the local tuples were
# a deliberate duplicate to avoid an uphill L3 -> L1 import into
# ``gw_config``, and moving the grammar down removes the reason for it.
from runtime.env_flags import ENV_FALSE as _FALSE   # noqa: F401
from runtime.env_flags import ENV_TRUE as _TRUE     # noqa: F401
from runtime.env_flags import env_bool as _env_flag  # noqa: F401


#: Paths already announced as taking the legacy serial-h5py introspect.
#: One line per path per process, not one per dataset: the fact being
#: reported is a property of the DEPLOYED LIBRARY, and repeating it per
#: dataset would bury it under itself.
_LEGACY_INTROSPECT_ANNOUNCED: set = set()


def _announce_legacy_introspect(path: str) -> None:
    """Say, once, that this file's geometry came from the OTHER HDF5 stack.

    The FFI has owned dataset introspection since 2026-08-22
    (``lrx_phdf5_dataset_geometry``).  A library built before that exports
    no such entry point, so a read-only handle still falls back to a
    serial-h5py open of the same path — legal, counted by
    ``file_io.hdf5_owner``, and exactly the cohabitation the metadata
    entry points exist to retire.  A writable handle refuses instead
    (``_introspect_dataset``); on a read-only one the fallback is forensic
    detail, so this receipt prints under ``LORRAX_DEBUG_PRINT`` only.
    """
    if path in _LEGACY_INTROSPECT_ANNOUNCED:
        return
    _LEGACY_INTROSPECT_ANNOUNCED.add(path)
    log.debug(f"  [SlabIO] {os.path.basename(path)}: dataset geometry read "
              f"through SERIAL h5py — the loaded FFI library predates "
              f"lrx_phdf5_dataset_geometry (2026-08-22), so two HDF5 library "
              f"instances touch this path.  Read-only on both sides, so it is "
              f"allowed and counted; a handle that could WRITE would refuse "
              f"here.  Rebuild to retire it: src/ffi/cpp/build.sh (CUDA leg), "
              f"config/perlmutter/build_ffi_host.sh (host leg).")


def _close_log_level() -> int:
    """Return 0=quiet production close or 2=driver debug detail.

    Storage-library progress is debug detail.  Worker errors remain
    unconditional below, but healthy drains, joins and ``H5Fclose`` calls do
    not belong in a production physics log.
    """
    return 2 if debug_print_enabled() else 0


def _stripe_policy(nranks: int) -> tuple[int, int]:
    """``(striping_factor, striping_unit_bytes)`` for a world of ``nranks``.

    Pure function of the rank count — no env, no MPI, no filesystem — so
    the policy can be tested at rank counts no allocation can reach.
    See the block comment above for the measurements behind every number.
    """
    # ponytail: ONE rule of the rank count; no file-size or payload-shape
    # branch.  Re-measured 2026-09-23 at the mu-batch Z-store pattern
    # (runs/runtime/io_layer_20260923, P16 OFI, 24 GiB, W/R GB/s): this
    # policy 16x1M 4.04/7.90; 16x4M 4.42/8.41; 32x4M 4.08/10.33; 64x4M
    # 3.65/11.73; the one-stripe directory default 0.61/0.88.  Wider
    # layouts buy read and cost write, and 4 MiB units lost ~30% on the
    # 2-D-tile ladder above, so no single alternative wins everywhere.
    n = max(1, int(nranks))
    count = min(max(n, _STRIPE_COUNT_MIN), _STRIPE_COUNT_MAX)
    # Unit: the power of two nearest in log2 to (nranks/16) MiB, clamped.
    # Integer arithmetic, no floats: double the unit each time nranks
    # passes the geometric midpoint between the current anchor and the
    # next (16*sqrt(2) ~ 22.6, 32*sqrt(2) ~ 45.3).  Written as an
    # exact integer comparison so it cannot drift with libm.
    unit = _STRIPE_UNIT_MIN
    while unit < _STRIPE_UNIT_MAX and 2 * n * n > (
            (unit // _STRIPE_UNIT_MIN) * 32) ** 2:
        unit *= 2
    return count, unit


def _stripe_count(nranks: int | None = None) -> int:
    """Lustre ``striping_factor`` in force: the policy, or the env override.

    ``LORRAX_PHDF5_STRIPE_COUNT`` overrides :func:`_stripe_policy`; unset
    or empty means the policy.  Anything else must be a plain int.  A typo
    here used to crash with a bare ``ValueError`` while the sibling
    ``LORRAX_PHDF5_STRIPE_SIZE_FS`` was silently replaced by ITS default —
    two neighbouring knobs, opposite failure modes (audit 2026-07-28).
    Both refuse loudly, naming the variable and the accepted grammar.

    ``-1`` ("stripe over every OST") is REFUSED rather than passed
    through.  It is the one value that looks like a maximum and measures
    like a failure: 0.105 GiB/s at 64 ranks / 32 GiB and 1.118 at 16
    ranks / 8 GiB, against 10.63 and 3.15 for the policy — 100x and 3x
    slower respectively (job 56389339, ``w_SC64``/``w_SC16``).  A
    number-of-OSTs-wide layout puts every rank on every OST, which is the
    maximum-contention arrangement, not the maximum-bandwidth one.
    """
    raw = os.environ.get("LORRAX_PHDF5_STRIPE_COUNT", "").strip()
    if not raw:
        return _stripe_policy(
            jax.process_count() if nranks is None else nranks)[0]
    try:
        val = int(raw)
    except ValueError:
        raise ValueError(
            f"LORRAX_PHDF5_STRIPE_COUNT={raw!r} is not a valid stripe "
            f"count: expected a plain integer (e.g. 16; 0 disables the "
            f"striping hints; -1 is refused, see below).") from None
    if val < 0:
        raise ValueError(
            f"LORRAX_PHDF5_STRIPE_COUNT={raw!r} is refused.  A negative "
            f"striping_factor means 'every OST on the filesystem', which "
            f"is the maximum-CONTENTION layout and measures like one: "
            f"0.105 GiB/s at 64 ranks writing 32 GiB, and 1.118 GiB/s at "
            f"16 ranks writing 8 GiB, against 10.63 and 3.15 for "
            f"stripe=nranks (job 56389339).  Pass a positive count, or "
            f"unset the variable and let the policy pick "
            f"min(max(nranks, {_STRIPE_COUNT_MIN}), {_STRIPE_COUNT_MAX}).")
    return val


def _stripe_size_bytes(nranks: int | None = None) -> int:
    """Lustre ``striping_unit`` in force, in bytes.

    ``LORRAX_PHDF5_STRIPE_SIZE_FS`` is the ``lfs setstripe -S`` spelling
    ("4M") and overrides :func:`_stripe_policy`; MPI-IO's ``striping_unit``
    hint wants bytes, so accept both spellings and normalise here.
    Malformed input REFUSES with the grammar: it used to be silently
    replaced by the 4 MiB default, so an explicit ``=4MiB`` A/B experiment
    quietly measured the default configuration (doctrine 3; audit
    2026-07-28 — the sibling ``LORRAX_PHDF5_STRIPE_COUNT`` refuses the
    same way).

    Lives here, beside the count, since 2026-08-06: the two are one
    policy and were previously resolved in two modules with two
    different notions of "the default".
    """
    raw = os.environ.get("LORRAX_PHDF5_STRIPE_SIZE_FS", "").strip()
    if not raw:
        return _stripe_policy(
            jax.process_count() if nranks is None else nranks)[1]
    mult = 1
    base = raw
    if raw and raw[-1] in "kKmMgG":
        mult = {"k": 1 << 10, "m": 1 << 20, "g": 1 << 30}[raw[-1].lower()]
        base = raw[:-1]
    try:
        return int(float(base) * mult)
    except ValueError:
        raise ValueError(
            f"LORRAX_PHDF5_STRIPE_SIZE_FS={raw!r} is not a valid stripe "
            f"size: expected '<number>[k|M|G]' in the `lfs setstripe -S` "
            f"single-letter-suffix grammar (e.g. '4M', '512k'; "
            f"'MiB'/'MB' spellings are not accepted).") from None


def _resolve_striping(nranks: int | None = None) -> tuple[int, int]:
    """Materialise the resolved striping into ``os.environ``; return it.

    WHY THIS EXISTS, and why it is not spooky action.  The FFI writer's
    hints are built in C++ (``ffi/cpp/phdf5/context.cc``) whose only
    input from an operator is ``getenv``: ``ffi.io.open_file`` passes a
    path, a mesh and a mode, so an explicit ``LORRAX_PHDF5_STRIPE_*``
    override has no other channel.  Exporting the resolved values before
    ``open_file`` is that channel.

    Consequences, deliberately:

    * an operator's explicit ``LORRAX_PHDF5_STRIPE_*`` still wins — it is
      read by the resolvers above and simply re-exported unchanged;
    * both writers see one value, so "the environment" remains a
      complete description of the layout, which is what makes the
      ``lfs getstripe`` readback in the bench harness meaningful;
    * the value is visible to anything that dumps ``os.environ`` in a run
      log, instead of being implicit in a library nobody can grep.

    WHAT THIS IS NO LONGER DOING (2026-08-06).  It used to be the ONLY
    thing keeping the two writers on one layout: with the variable unset,
    ``context.cc`` fell back to the literals ``"16"`` and 1 MiB while
    :func:`_stripe_policy` resolved ``clamp(nranks, 4, 128)`` and the
    1→4 MiB ramp, and the disagreement was masked purely by the fact
    that ``_FfiBackend.__init__`` calls this immediately before
    ``_open_file()``.  A caller reaching ``ffi.io.open_file`` DIRECTLY
    got the old constants, silently.  The C++ now derives the same
    policy from ``ctx->world_size`` (``stripe_policy_count`` /
    ``stripe_policy_unit`` there transcribe ``_stripe_policy`` here, and
    ``tests/test_slab_io_routing.py`` compiles them and diffs the two
    over 0..4100 ranks), so the agreement is by construction and this
    function is back to being only what its name says: the operator
    override's channel to C++, and a run log's record of the layout.

    NO LONGER EXPORTS (2026-10-16, GATE env-frozen).  Writing these two keys
    into the process environment at every SlabIO open raced native threads'
    ``getenv`` (glibc: a new key reallocates ``environ``): the rc 139 start-up
    SIGSEGV, the rocBLAS warm-up thread faulting in HSA's ``getenv`` while this
    ran before the WFN.h5 open (``runtime.env_guard``).  Nothing needed the
    export: an operator's override is already in the environment, where the
    C++ reads it (number + optional K/M/G, as the docs spell it), and unset the
    C++ derives this same policy from the world size (``stripe_policy_count``/
    ``_unit``; transcriptions agree at every world size 0..4100, checked
    2026-10-16 -- the test named above is not in this tree).  The resolved layout is returned for
    the caller's run-log line, and the operator values are still validated here.
    """
    return _stripe_count(nranks), _stripe_size_bytes(nranks)


def file_stripe_layout(path: str) -> tuple[int, int] | None:
    """The stripe layout the FILE ACTUALLY HAS, or ``None`` if unknowable.

    This is a DIFFERENT question from :func:`_stripe_count`, which is the
    layout we would REQUEST.  A Lustre layout is a property of the inode,
    fixed at create (see :func:`_replace_inode_for_write`), so on a
    ``mode='r'`` open of a file LORRAX did not write the policy is inert
    and *this* is the only number that governs the read.  Every ``WFN.h5``
    is in that class: ``pw2bgw`` creates it, not us.

    WHY THIS EXISTS.  ``striping_factor`` sets ``cb_nodes =
    min(striping_factor, nranks)``, so a one-stripe file pins the read to a
    SINGLE aggregator at any rank count.  Measured 2026-08-06, ``lfs
    getstripe -c -S`` on two production files --
    ``pre_august/ZG_yifan/WFN.h5`` and ``int0807_art/bse/WFN.h5`` -- both
    return ``stripe_count 1, stripe_size 1 MiB``, which is also
    ``/pscratch``'s directory default.  The ledger's cold-read ladder at 64
    ranks puts a 1-stripe file at ~0.6-0.8 GiB/s against 5.6 for a striped
    one.  No LORRAX code change reaches it -- the remedy is ``lfs setstripe``
    on the deck directory BEFORE ``pw2bgw``, or ``lfs migrate`` after.

    Nothing in the tree reported this before: ``_FfiBackend.__init__`` logs
    striping only on ``mode='w'``, deliberately, because on a read the
    POLICY is meaningless.  The file's own layout is not, and it was the
    dominant term nobody could see.

    Returns ``(stripe_count, stripe_size_bytes)``.  ``None`` when the path
    is not on Lustre, carries a composite (PFL) layout, or the read fails
    for any reason -- this is an observation, never a gate, and must not
    break a read.

    READ FROM THE ``lustre.lov`` XATTR, NOT ``lfs`` (2026-09-23).  The
    ``lfs`` probe did not answer in production: zeta_mubatch_20260923
    p4u_cri3_p16/gwjax.log reports "layout=UNKNOWN" for a WFN.h5 that is a
    plain 1 x 1 MiB Lustre file (``lfs getstripe`` on a login node).  The
    xattr is the same ``lov_user_md`` the ``lfs`` binary decodes, needs no
    subprocess, and answered on compute nodes
    (runs/runtime/io_layer_20260923/p4_stripe: 1x1M, 4x1M, 8x4M, 16x4M,
    16x16M, each matching the requested hint).
    """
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
    if not debug_print_enabled() and nbytes < _LARGE_READ_LAYOUT_BYTES:
        return
    _READ_LAYOUT_ANNOUNCED.add(canonical)
    layout = file_stripe_layout(path)
    if layout is None:
        log.info(
            f"  [SlabIO.phdf5_ffi] {os.path.basename(path)} mode=r "
            f"bytes={nbytes if nbytes >= 0 else 'UNKNOWN'} "
            "file stripe layout=UNKNOWN (no plain lustre.lov layout: not "
            "Lustre, or a composite layout); "
            "collective read aggregation cannot be predicted")
        return
    count, unit = layout
    ranks = int(jax.process_count())
    cb_nodes = min(int(count), ranks)
    log.info(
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
    """Make a large-file H5Dread distinguishable from a frozen process, without waiting for it.

    Rank 0, a file of at least ``_LARGE_READ_LAYOUT_BYTES``: START at dispatch, then a daemon
    thread polls the result (``is_ready``: no stream synchronization) and prints PROGRESS every
    ``_READ_HEARTBEAT_SECONDS`` and COMPLETE once the bytes have landed (elapsed from dispatch).
    Yields ``watch(result)``; the read is never waited for here, so the caller's thread runs on.
    A dispatch that raises prints FAILED.
    """
    pending: list = []
    if not _rank0():
        yield pending.append
        return
    try:
        file_bytes = int(os.path.getsize(path))
    except OSError:
        file_bytes = -1
    if file_bytes < _LARGE_READ_LAYOUT_BYTES:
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
        while not all(r.is_ready() for r in pending):
            now = time.monotonic()
            if now >= beat:
                beat = now + _READ_HEARTBEAT_SECONDS
                log.info(
                    f"  [SlabIO.read] PROGRESS {label} "
                    f"elapsed={now - started:.1f} s; "
                    "collective H5Dread has not returned")
            time.sleep(delay)
            delay = min(2 * delay, 0.25)
        log.info(
            f"  [SlabIO.read] COMPLETE {label} "
            f"elapsed={time.monotonic() - started:.1f} s")

    threading.Thread(target=landed, name="lorrax-slabio-read-progress",
                     daemon=True).start()


def _replace_inode_for_write(path: str) -> None:
    """Rank-0 unlink + barrier so ``mode='w'`` REPLACES the file's inode.

    Called by the one PHDF5 writer before any rank opens the file,
    UNCONDITIONALLY of ``lfs`` availability. Rationale: a Lustre
    stripe layout is a property of the INODE, fixed at create time —
    ``lfs setstripe``, MPI-IO's ``striping_factor`` hint and
    ``H5Fcreate(H5F_ACC_TRUNC)`` are all no-ops against an existing
    inode, so a rerun over an existing 1-stripe file keeps 1 stripe
    forever (measured: job 7876423 funnelled 13.3 GB of ``V_qmunu``
    through a single OST).  The only unlink used to live inside the
    deleted ``lfs setstripe`` prestripe helper AFTER its lfs-missing
    early return, i.e. it never ran in the production apptainer image
    (audit 2026-07-28).

    ``os.path.lexists`` (not ``exists``) so a dangling symlink is also
    replaced; a live symlink is announced before removal because the
    new file lands at ``path`` itself, not at the link's old target.
    A failed unlink RAISES rather than falling through: proceeding
    would H5F_ACC_TRUNC the old inode and silently inherit its stripe
    layout — ``mode='w'`` is a replace contract.
    """
    if _rank0() and os.path.lexists(path):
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
    _barrier("slab_io_replace_inode")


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


# ---------------------------------------------------------------------------
# The MPI world this context ACTUALLY has, vs the one it was opened for
# ---------------------------------------------------------------------------
#
# MEASURED, job 56389339, 4 nodes / 16 ranks, ``srun --mpi=pmi2`` (the wrong
# PMI flavour for this stack; the right one is ``cray_shasta``):
#
#     MPI_Comm_size(MPI_COMM_WORLD) == 1 on every rank
#     jax.process_count()           == 16
#     ... 8 hostile geometries written and read back BIT-EXACT, rc=0,
#         file 16-striped and fully populated, no warning anywhere.
#
# Nothing in the stack noticed.  ``ffi.io.open_file`` checks ``p*q ==
# jax.process_count()``, and ``shard_index.h::validate_shard_encoding`` checks
# ``prod(mesh_shape) == ctx->world_size`` — but ``ctx->world_size`` is
# ``jax.process_count()``, passed down from Python.  Both checks compare JAX
# to JAX and agree.  The MPI communicator that H5Dwrite actually collects on
# is never consulted, so a PMI-mismatched launch gives every rank a private
# singleton MPI_COMM_WORLD and 16 unsynchronised writers on one file.
#
# It "works" only because the hyperslabs happen to be disjoint and each rank
# is writing its own byte ranges: there is no collective handshake left to
# fail.  Change the geometry so two ranks touch one HDF5 chunk, or let one
# rank's metadata update race another's, and it is silent corruption with
# rc=0 — which is precisely the class of defect the collective path exists
# to make impossible.
#
# With collective writes ON (the current default) the same launch does NOT
# survive, but it does not diagnose either: it dies inside Cray ROMIO as
#     Out of memory in .../ad_cray/ad_cray_write_coll.c, line 669
# followed by MPI_Abort and "HDF5: infinite loop closing library".  That is
# the SAME line ``stage/phdf5_stage_cray.sh`` documents as a known Cray-MPICH
# >=1 GB/rank OOM whose remedy was independent transfers (the env switches
# for them are removed).  An operator who followed that documented
# remedy converted the loud crash into the silent-wrong-answer regime above.
# So the misdiagnosis is not hypothetical; the tree points at it.
#
# Hence: ask MPI, once, at the first collective open.  The verdict is
# rank-invariant by construction (every rank compares its own
# MPI_Comm_size against a replicated jax.process_count()), so it refuses
# everywhere or nowhere — the only kind of refusal a collective tolerates.
#
# CALLED ON EVERY PATH THAT OPENS A FILE COLLECTIVELY.  Both of them:
# ``_FfiBackend.__init__`` (tier 1) and ``_MpiHostBackend.__init__``
# (tier 2).  Tier 2 had no guard until 2026-08-06 even though it is a
# routine multi-process route — a guard installed on one of two routes is
# a guard on neither.  The remaining ``h5py.File`` opens in this package
# are rank-0-only serial handles (``_introspect_dataset``, the deferred
# attribute write in ``close``); they derive no per-rank hyperslab and
# collect on nothing, so there is no MPI world for them to disagree with.
_MPI_WORLD_VERDICT: dict[str, tuple[str, str]] = {}


def _mpi_world_verdict(mpi_size, proc_count, probe_detail, *,
                       tier="PHDF5_FFI"):
    """Pure decision function for the MPI-world guard — ``(verdict, msg)``.

    Split out from the ctypes probe so it can be tested without an MPI.
    ``verdict`` is one of ``"ok"``, ``"unprobed"``, ``"refuse"``.

    The UNPROBED case warns and the MISMATCH case refuses.  That asymmetry
    is deliberate — "we could not check" and "we checked and it is broken"
    are different facts.  The mismatch has no downgrade, because CLAIMS 68
    measured what proceeding costs — with
    a private singleton ``MPI_COMM_WORLD`` per rank the 8 hostile
    geometries wrote and read back bit-exact at rc=0, correctly striped,
    and only because disjoint hyperslabs need no collective handshake.
    Two ranks on one chunk would be silent corruption. There is nothing
    to downgrade to.
    """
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
        "Check that PYTHONPATH reaches <lorrax>/src before looking at any "
        "library -- src/ffi/cpp/run_shifter.sh sets it for you."),
    "probe": (
        "probe_target's reason above is three-way, and each state is a "
        "DIFFERENT repair:\n"
        "            * 'unknown target'      -- this platform's library "
        "never carried the handler.  Rebuild it (GPU leg "
        "src/ffi/cpp/build.sh, CPU leg config/perlmutter/build_ffi_host.sh) "
        "and re-stage.\n"
        "            * 'could not be loaded' -- the .so may be perfectly "
        "good; the loader could not open it.  Fix LD_LIBRARY_PATH / the "
        "Shifter bind-mounts, and measure INSIDE the container: a "
        "login-node ldd lies about this closure (slab_io.md, Failure "
        "modes).\n"
        "            * 'does not export'     -- a stale .so is first on "
        "the path.  Read the PROVENANCE file stamped beside it "
        "(src/ffi/cpp/stage/stamp_provenance.sh) and compare it with the "
        "build you meant to be running."),
    "mpi": (
        "the write handler IS present; MPI could not bootstrap, which is a "
        "LAUNCHER fact and not a library one.  Launch under a "
        "PMI-providing launcher: on Perlmutter/Shifter that is "
        "`srun --mpi=cray_shasta` (pmi2 and pmix both yield singleton MPI "
        "against shifter's Cray MPICH -- src/ffi/cpp/run_shifter.sh).  A "
        "bare `python3` inside an salloc has every SLURM variable and no "
        "PMI server, and is not a supported multi-rank launch."),
}

#: PMI/PMIx variable spellings a launcher (srun --mpi=pmi2/pmix,
#: mpiexec.hydra, mpirun) leaves in the environment.  Prefix-matched so the
#: versioned PMIx names (PMIX_SERVER_URI21, ...) are covered.  Plain SLURM
#: batch variables (SLURM_JOB_ID etc.) are deliberately NOT in this list: a
#: bare ``python`` inside an sbatch allocation has all of those and still no
#: PMI server to register with — that is exactly the failing launch shape.
_MPI_LAUNCHER_ENV_PREFIXES = ("PMI_", "PMIX_")
_MPI_LAUNCHER_ENV_VARS = ("HYDI_CONTROL_FD",)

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

    A launcher PMI environment settles it — that is the environment every
    green multi-rank run had (CLAIMS rows 3, 17).  Without one, probe the
    exact call the tier would make (``lrx_phdf5_init_mpi`` in the loaded
    .so) in a throwaway subprocess; see :func:`_mpi_singleton_probe`.

    NOTE what this does and does not prove.  A PMI environment proves a
    launcher registered this process; it does NOT prove the PMI flavour
    matches the MPI library.  A mismatch (``srun --mpi=pmi2`` against
    Shifter's Cray MPICH) yields singleton MPI — every rank sees
    ``MPI_Comm_size()==1`` — which no probe here detects.  That one is
    caught later and unconditionally by :func:`_assert_mpi_world`, at the
    first collective open, against the LIVE communicator.
    """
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
    # The child is handed a PATH, not a platform, and opens the .so itself —
    # so it cannot go through ffi_loader._bind_c_abi and has to know the
    # naming rule.  cpp/common/c_abi.h suffixes the HOST leg's C ABI with
    # ``_host`` so the two platform libraries share no dynamic symbol
    # (KNOWN_FAILURES L1); a pre-2026-08-08 .so of either leg has only the
    # unsuffixed name.  Ask for both, refuse if neither is there — a probe
    # that silently found no entry point would report "MPI cannot bootstrap"
    # for a build problem.
    child = ("import ctypes, sys\n"
             "lib = ctypes.CDLL(sys.argv[1], mode=ctypes.RTLD_GLOBAL)\n"
             "for _n in ('lrx_phdf5_init_mpi_host', 'lrx_phdf5_init_mpi'):\n"
             "    _f = getattr(lib, _n, None)\n"
             "    if _f is not None:\n"
             "        _f(); break\n"
             "else:\n"
             "    raise SystemExit('no lrx_phdf5_init_mpi entry point in '\n"
             "                     + sys.argv[1])\n")
    return _mpi_singleton_probe(child, f"MPI_Init_thread ({platform} FFI)",
                                argv_extra=(so,))


def _default_ffi_platform() -> str:
    """The FFI library key of this process's devices, from their vendor
    (``lxkit.device_vendor``); a vendor without a library passes through."""
    from lxkit import FFI_PLATFORM_MAP, device_vendor
    vendor = device_vendor(jax.devices()[0])
    return FFI_PLATFORM_MAP.get(vendor, vendor)


def probe_availability(platform: str | None = None) -> tuple[bool, str, str]:
    """``(ok, stage, reason)`` — can this process write one tile per rank?

    Two things must hold, and they fail for unrelated reasons, so the
    stage is reported alongside the verdict:

    1. this platform's FFI library exports ``lorrax_phdf5_write`` and
       ``lorrax_phdf5_write_independent`` (the file-order row-block write,
       :func:`_file_order_plan`; a library built before 2026-09-25 lacks it
       and is refused by name here rather than at the first write).  Probed
       with :func:`ffi_loader.probe_target`, not a bare ``has_target``:
       its three-state reason separates "never built with the handler"
       (rebuild) from "could not be loaded" (``LD_LIBRARY_PATH``) from
       "a stale .so is first on the path" — a distinction that cost
       workstream P a day, and the distinction the refusal's *fix* line
       is keyed on.
    2. MPI can bootstrap here.  Handler presence is NOT capability: the
       write calls ``MPI_Init_thread``, and on a bare launch with no PMI
       environment Intel MPI aborts the process inside ``MPIR_pmi_init``
       (job 7884926 — the fastloop's bare P=1 gw stage died at the first
       collective H5Fcreate).

    Cached per process; the answer cannot change and probing can cost a
    subprocess.
    """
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
    """``(ok, reason)`` — can ``platform``'s library serve a slab READ?

    Probes the multi-window read target (``lorrax_phdf5_read_kchunk_union``,
    the one :meth:`_FfiBackend.read_slabs` dispatches) through
    :func:`ffi_loader.probe_target`, whose three-state reason separates
    "not a target of this library" from "the library could not be loaded"
    from "loaded but does not export the symbol" — three different fixes,
    which is why the reason comes back verbatim instead of a bool.

    NOT cached, and deliberately NOT sharing :func:`probe_availability`'s
    ``_AVAILABILITY``.  That one memoises a single verdict with no platform
    key, which is fine for the write entry point (it asks once, about here) and
    wrong for this one: the only way a caller uses this is a
    ("CUDA", "cpu") ladder, and a platform-blind cache would hand the FIRST
    platform's answer back for the second — reporting a host library that
    exports the handler on a node where only the CUDA one does.  The probe
    is a symbol lookup on an already-loaded library, so there is nothing to
    memoise anyway; ``probe_availability``'s cache is there for the MPI
    bootstrap subprocess, which this entry point does not run.

    Never raises: a broken ``ffi_loader`` import is a reason, not a crash,
    because the caller is choosing between transports.
    """
    if platform is None:
        platform = _default_ffi_platform()
    try:
        from ffi.common.ffi_loader import probe_target
        return probe_target("lorrax_phdf5_read_kchunk_union", platform)
    except Exception as exc:                          # pragma: no cover
        return False, (f"ffi.common.ffi_loader is unavailable "
                       f"({type(exc).__name__}: {exc})")


def assert_available(platform: str | None = None) -> None:
    """Refuse, naming the failed probe, if the tile path cannot run here.

    THE ONLY REFUSAL LEFT ON THIS AXIS.  There used to be three tiers and
    a router, and the router's job was to pick a lesser transport when
    this probe failed; the lesser transports are gone (see
    ``file_io.slab_io``'s module docstring), so a failed probe is now a
    plain "this deployment cannot do the thing" and says which part.

    Nothing here is about process count.  The old refusals all keyed on
    ``process_count() > 1`` because the tier they guarded was legal at
    exactly one process; this one is not legal-at-P=1-only, it is the
    only path there is, so it either works or the deployment is broken.
    """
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
    """The run geometry, as a one-line fragment for the refusal.

    Printed WITH the decision, on purpose.  No archived multi-node log
    records a node count, so settling "does phdf5 work across nodes"
    needed an archaeology pass rather than a grep.  The geometry belongs
    next to the decision it qualifies.

    SLURM's own node count is reported when present but is NOT the
    primary source, and the spelling matters.  Measured inside the
    Shifter container on Perlmutter, 2026-08-05, ``srun -N 4 -n 16``:
    ``SLURM_NNODES=4``, ``SLURM_NTASKS=16`` and ``SLURM_JOB_NODELIST``
    are all present, while ``SLURM_JOB_NUM_NODES`` is ABSENT — it is a
    batch/allocation-level variable, not a step-level one.  JAX's own
    process/device counts do not depend on the launcher's vocabulary at
    all, so they come first.
    """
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


# ``_shard_read_plan`` — the per-device (local_shape, dst, disk) hyperslab
# arithmetic — was DELETED on 2026-08-11.  It was written in the 2026-07-28
# audit as the single source of truth for a clip that TWO backends had
# copy-pasted (``_slab_io_allgather``'s sharded fast path and
# ``_slab_io_mpi_host.read_slab``), and both of those backends went away
# with the tier deletion at 233a830d.  Nothing has called it since; the FFI
# read path does its own clipping in ``_normalize_valid_shape`` plus the C
# handler's rank arithmetic.  A de-duplication helper whose duplicates are
# both gone is not a helper.


# The ``lfs setstripe`` prestripe helper that used to live here was
# DELETED (owner-approved, 2026-07-31): the production apptainer image
# does not ship ``lfs``, so it had never once set a stripe (measured,
# job 7876423 — both output files came back ``lmm_stripe_count: 1``).
# The Lustre layout is requested through MPI-IO's ``striping_factor``/
# ``striping_unit`` hints instead, which ROMIO applies via ``llapi``
# with no binary on PATH (``_slab_io_mpi_host._mpi_io_hints``;
# ``ffi/cpp/phdf5/context.cc``).  The ``mode='w'`` inode replace is
# :func:`_replace_inode_for_write`, unconditional of ``lfs``.

# Lazy imports happen inside the class methods; module-level imports
# of ffi.io would break users who don't build the FFI .so.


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

#: Per-rank bytes of one file-order piece.
_FILE_ORDER_PIECE_BYTES = 64 << 20
#: Shortest contiguous file run per rank that is written independently.  The
#: P16 bench: 1.2 MB runs 4.2 GB/s independent vs 2.6 collective; 76 kB runs
#: 0.8 vs 2.6; 12.6 kB runs 0.5 vs 4.1.
_FILE_ORDER_MIN_RUN = 1 << 20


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


def _piece_schedule(k, vshape, steps, rows):
    """The ``(idx..., c0)`` loop of a file-order plan as a static mixed radix.

    Piece ``j`` of the loop (axes before ``k`` outermost, ``c0`` innermost,
    the order ``_file_order_pieces`` and ``_read_file_rows`` walk) starts at
    ``min(i_a * steps[a], vshape[a] - steps[a])`` on each axis ``a < k`` and at
    ``ic * rows`` on axis ``k``, where ``(i_0, ..., i_{k-1}, ic)`` are the
    digits of ``j`` in this radix.  Shape-determining, so it is static: the
    piece programs compute their slice starts from a device-resident counter
    and no start vector is placed per piece.
    """
    radix = tuple(-(-int(vshape[a]) // int(steps[a])) for a in range(k))
    lim = tuple(int(vshape[a]) - int(steps[a]) for a in range(k))
    return (int(k), radix, tuple(int(s) for s in steps), lim,
            -(-int(vshape[k]) // int(rows)), int(rows))


def _schedule_starts(j, schedule, n):
    """Slice starts of piece ``j`` (a traced int32 scalar) under ``schedule``."""
    k, radix, steps, lim, nc, rows = schedule
    starts = [jnp.int32(0)] * n
    rest = j // nc
    for a in reversed(range(k)):
        starts[a] = jnp.minimum((rest % radix[a]) * steps[a], lim[a]).astype(jnp.int32)
        rest = rest // radix[a]
    starts[k] = ((j % nc) * rows).astype(jnp.int32)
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
            return jax.lax.all_to_all(
                out, remaining, split_axis=k, concat_axis=combined_src,
                tiled=True)
        for ax in remaining:
            src = next((d for d in range(n) if source[d] == (ax,)), None)
            if src is not None:
                out = jax.lax.all_to_all(out, ax, split_axis=k,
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


def _write_route(shape, vshape, spec, itemsize, mesh, ds_shape):
    """How ``write_slab`` sends one operand: ``None``, ``"as-is"`` or a piece plan.

    :func:`_file_order_plan`, demoted to the collective write (``None``) where
    the explicit row exchange would not preserve the global order
    (:func:`_file_order_move_supported`).  ``write_slab`` dispatches on it and
    ``write_device_scratch`` prices it, so the two cannot disagree.
    """
    shape = tuple(int(d) for d in shape)
    plan = _file_order_plan(shape, tuple(int(v) for v in vshape),
                            _spec_axes(spec, len(shape)), int(itemsize),
                            int(mesh.size), tuple(mesh.axis_names),
                            tuple(int(d) for d in ds_shape))
    if plan not in (None, "as-is") and not _file_order_move_supported(spec, shape, plan[0], mesh):
        return None
    return plan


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
    lead_axis = max((a for a in range(k) if int(vshape[a]) > 1), default=None)
    steps = tuple(lead if a == lead_axis else 1 for a in range(k))
    schedule = _piece_schedule(k, vshape, steps, rows)
    counter = jax.ShapeDtypeStruct((), jnp.int32, sharding=NamedSharding(mesh, P()))
    rows_spec = NamedSharding(mesh, P(*([None] * k), tuple(mesh.axis_names),
                                      *([None] * (n - k - 1))))
    peak = 0
    for take_k in sorted({shape[k] if whole else min(rows, int(vshape[k]) - c0)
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
    lead_axis = max((a for a in range(k) if int(vshape[a]) > 1), default=None)
    steps = [lead if a == lead_axis else 1 for a in range(k)]
    schedule = _piece_schedule(k, vshape, steps, rows)
    j = _piece_counter(mesh)
    for idx in itertools.product(*(range(0, int(vshape[a]), steps[a]) for a in range(k))):
        # A short last lead block starts earlier, so every piece has one
        # compiled shape and stays inside the valid extent; the rows it
        # re-covers get the bytes an earlier piece already wrote.
        idx = tuple(min(i, int(vshape[a]) - steps[a]) for a, i in enumerate(idx))
        for c0 in range(0, int(vshape[k]), rows):
            real = min(rows, int(vshape[k]) - c0)
            take_k = int(A.shape[k]) if whole else real
            sizes = tuple(steps) + (take_k,) + tuple(int(d) for d in A.shape[k + 1:])
            take = _file_order_take(mesh, tuple(int(d) for d in A.shape), A.dtype, k,
                                    sizes, -(-take_k // p) * p, A.sharding.spec,
                                    schedule)
            p_off = (tuple(int(off[a]) + idx[a] for a in range(k))
                     + (int(off[k]) + c0,) + tuple(int(o) for o in off[k + 1:]))
            p_valid = tuple(steps) + (real,) + tuple(int(v) for v in vshape[k + 1:])
            piece, j = take(A, j)
            yield piece, p_off, p_valid



def _file_order_read_plan(shape, vshape, spec, itemsize, mesh, ds_shape):
    """Bounded file rows for fully distributed payloads; no replicated gather.

    Reuse the writer's row budget and rank-order proof. The split axis and
    leading indices must be replicated in the destination; every mesh axis
    must instead own a later dimension. Unsupported layouts retain the
    ordinary collective read.
    """
    source = _spec_axes(spec, len(shape))
    plan = _file_order_plan(shape, vshape, source, itemsize, int(mesh.size),
                            tuple(mesh.axis_names), ds_shape)
    if plan is None or plan == "as-is":
        return None
    k = plan[0]
    used = tuple(a for e in source[k + 1:] if e for a in e)
    if (any(source[:k + 1]) or len(used) != len(mesh.axis_names)
            or set(used) != set(mesh.axis_names)
            or not _file_order_move_supported(spec, shape, k, mesh)):
        return None
    return plan


@functools.lru_cache(maxsize=None)
def _file_order_read_insert(mesh, shape, dtype, spec, k, compact_shape,
                            carrier_shape, real_rows, schedule):
    """Pad one compact file piece, inverse-exchange it and donate its owner.

    Staging scales as one bounded piece/P, independent of total k rows and
    matrix extent. The resident output is global_bytes/P. Both CPU and GPU
    use the existing FFI read and the same native XLA collectives.
    """
    n = len(shape)
    axes = tuple(mesh.axis_names)
    source = _spec_axes(spec, n)
    file_spec = P(*([None] * k), axes, *([None] * (n - k - 1)))

    def insert(dst, piece, j):
        starts = _schedule_starts(j, schedule, n)    # device-resident counter
        pad = [(0, int(carrier_shape[d]) - int(compact_shape[d]))
               for d in range(n)]
        piece = jnp.pad(piece, pad)
        combined = next((d for d in range(k + 1, n)
                         if source[d] == axes and len(axes) > 1), None)
        if combined is not None:
            piece = jax.lax.all_to_all(piece, axes, split_axis=combined,
                                      concat_axis=k, tiled=True)
        else:
            for ax in reversed(axes):
                d = next(d for d in range(k + 1, n) if source[d] == (ax,))
                piece = jax.lax.all_to_all(piece, ax, split_axis=d,
                                          concat_axis=k, tiled=True)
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


# ---------------------------------------------------------------------------
# The logical extent of a slab — derived, not configured
# ---------------------------------------------------------------------------
#
# decisions.md 2026-08-04, "Padding is SlabIO's business, not the caller's":
# a caller states LOGICAL shapes only.  ``valid_shape`` therefore DEFAULTS to
# the operand's own extent clipped to the dataset, and survives only as an
# OVERRIDE for the ragged-chunk case (a chunk buffer whose tail is not part of
# the write, which SlabIO cannot derive because both extents are legitimate).
#
# The derivation is the whole point of the entry: it is exactly the arithmetic
# that every call site used to do by hand, and getting it wrong at any one of
# them produced a wholly-padded rank, an overrun, or a silent prefix write.
def _derive_valid_shape(
    slab_shape: Sequence[int],
    offset: Sequence[int],
    ds_shape: Sequence[int],
) -> tuple[int, ...]:
    """``min(slab, dataset - offset)`` per dim, floored at 0.

    ``slab_shape`` is the PHYSICAL extent the caller handed us (possibly
    padded for mesh divisibility); ``ds_shape`` is the dataset's LOGICAL
    extent.  The clip is what turns "my buffer has pad rows" into "those
    rows are not part of the file", with no caller-side arithmetic.

    A slab that starts past the end of the dataset yields 0 on that dim,
    i.e. a globally empty request, which is a legitimate no-op rendezvous
    (every rank selects nothing) and not a refusal.
    """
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
    """Return the logical on-file extent inside a possibly padded slab.

    ``slab_shape`` is the physical JAX array shape.  ``ds_shape`` is the
    dataset's own extent — a REPLICATED quantity (it comes from the
    create_dataset call, the auto-create global shape, or a metadata read
    every rank performs), which is what makes the bounds verdict below
    rank-invariant.

    ``valid_shape=None`` (the ordinary case) derives the extent via
    :func:`_derive_valid_shape`.  An explicit ``valid_shape`` is the
    ragged-chunk override: it must fit inside the physical slab, and
    ``offset + valid_shape`` must fit inside the dataset — an override
    that overruns is a REFUSAL, because the caller asserted an extent
    SlabIO has no licence to silently shrink.

    ``ds_shape=None`` means the dataset does not exist yet and is about
    to be created at exactly ``slab_shape``; then the whole slab is
    valid by construction.
    """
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


# ---------------------------------------------------------------------------
# The same clip, once per (rank, window) — the multi-window read's table
# ---------------------------------------------------------------------------
#
# :meth:`_FfiBackend.read_slabs` asks the C++ union handler for n windows of
# ONE common slab shape in ONE H5Dread, and the handler shifts each rank onto
# its own block of every window before it selects.  So each rank needs its OWN
# count row per window, and that row is exactly :func:`_derive_valid_shape` of
# (the rank's block shape, the rank's offset INSIDE the window, the window's
# valid extent) — the same clip the one-rectangle path applies, evaluated
# world x n_windows times.
#
# THE TABLE USED TO LIVE IN THE PSI LOADER (``file_io/wfn_loader.py``'s
# ``_build_phdf5_clamped_counts``), one import away from the clip it was
# applying, and the two DIVERGED on the band axis: the loader's copy clipped
# to ``mnband`` (the FILE extent) while its own serial reader clipped to
# ``b_hi`` (the LOGICAL window) and zeroed the rest.  A load refuses
# ``b_hi > mnband``, so the file clip is never the tighter of the two — it
# fires only past EOF and NOT on the pad rows between ``b_hi`` and
# ``b_lo + nb_padded``.  Those rows came back holding real file bands on the
# collective path and zeros on the serial one, on every request whose band
# count did not divide the world size; the parity harness's own geometry
# happened to divide, which is why it went unseen (22049c3, fixed 2026-08-06).
# Layout and clip now live in THIS file, three definitions apart, and the
# caller states LOGICAL extents only — which is the rule ``valid_shape``
# already follows for one rectangle.  That is the whole reason the table
# moved: the divergence class dies structurally rather than by a test.


def _normalize_window_tables(
    *, name: str, offsets, valid_shapes, ndim: int,
) -> tuple[np.ndarray, np.ndarray]:
    """The two per-window tables as ``(n, ndim)`` int64 — or a REFUSAL.

    ``read_slabs`` reads n windows of ONE slab shape, so the tables describe
    the same n windows and must agree with each other on n and with the slab
    on ndim.  Checked HERE, by name and with both shapes, because neither
    mismatch has a symptom downstream: the tables are dispatched into a
    compiled ``shard_map`` whose complaint would name a traced buffer, and a
    table at the wrong ndim is read row-major by the C++ handler as a
    different set of windows entirely — a wrong hyperslab that returns
    rc=0 data.  Rank-invariant: every rank builds these from the same
    request.
    """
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
# Dataset geometry — the replicated record that makes the derivation legal
# ---------------------------------------------------------------------------
class _DatasetGeometry:
    """Per-handle record of each dataset's LOGICAL shape and dtype.

    Every entry is written from a RANK-INDEPENDENT quantity: the shape
    passed to ``create_dataset`` (SPMD by contract), the ``global_shape``
    an auto-creating ``write_slab`` used, or a metadata read that every
    rank performs on the same file.  So ``_known_shape`` returns the same
    tuple on every rank, which is the precondition for deriving
    ``valid_shape`` from it — a per-rank dataset shape would put the
    ranks back on different sides of the bounds test.

    The record is authoritative because ``create_dataset`` REFUSES a
    shape/dtype change on an existing dataset (decisions.md 2026-08-04);
    without that rule an ``H5Dopen`` of a differently-shaped dataset
    would leave this dict describing geometry the file does not have.

    THAT REFUSAL IS THE C HANDLER'S, not this class's.  A Python
    ``_refuse_geometry_change`` method used to live here and raise the
    reuse-or-refuse ValueError; it was DELETED on 2026-08-11 with zero
    callers.  ``lrx_phdf5_ensure_dataset`` performs the same check
    collectively on every rank, which is where it has to be — a Python
    twin can only see the ranks that reach it, and the two could disagree.

    The emulated tier has its own Python twin of that rule, and it is not
    the one deleted above: ``_slab_io_serial._SerialBackend.create_dataset``
    restates reuse-or-refuse in Python because it never calls
    ``lrx_phdf5_ensure_dataset`` at all — there is no C handler on that
    path.  The 2026-08-11 argument does not reach it either, because the
    tier exists only at ``process_count() == 1``: with exactly one rank,
    "a Python twin can only see the ranks that reach it" is a distinction
    without a difference.  If the two wordings ever have to say the same
    thing, they are ``_slab_io_ffi``'s C call and that method.

    The geometry and normalisation helpers below are shared, not private
    to this transport: ``_slab_io_serial`` imports ``_DatasetGeometry``,
    ``_normalize_slab_request``, ``_normalize_valid_shape``,
    ``_normalize_window_tables``, ``_replace_inode_for_write``,
    ``_sharding_to_axis_info``, ``_shard_divisors``,
    ``_validate_block_divisible``, ``_apply_dataset_attrs`` and
    ``mesh_divisible_shape`` from here.  They are underscore-private to the
    package, not to this module, and changing one changes both tiers.
    """

    def _geom_init(self) -> None:
        self._ds_geom: dict[str, tuple[tuple[int, ...], "np.dtype"]] = {}

    def _remember_geom(self, name: str, shape, dtype) -> None:
        self._ds_geom[str(name)] = (
            tuple(int(s) for s in shape), np.dtype(dtype))

    def _known_shape(self, name: str) -> tuple[int, ...] | None:
        got = self._ds_geom.get(str(name))
        return None if got is None else got[0]


def _shard_divisors(
    *,
    axis_count_per_dim: Sequence[int],
    axis_flat: Sequence[int],
    mesh_shape: Sequence[int],
    ndim: int,
) -> tuple[int, ...]:
    """Per-dim product of the mesh axis sizes sharding that dim (1 = replicated).

    The divisor the FFI's equal-block rank arithmetic needs each dim to
    be a multiple of — which is also JAX's own divisor for building a
    ``NamedSharding`` block over that dim.  Read by
    :func:`_validate_block_divisible`.
    """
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
    """Reject a (shape, spec) pair that cannot form equal block shards.

    NOT a SlabIO padding requirement — decisions.md 2026-08-04 takes
    divisibility out of the caller's contract, and this check is what is
    left after it: a restatement of JAX's OWN constraint, raised early
    and with the numbers named.

    MEASURED (gate ``PADRANK_CASE=nodiv``, job 7888644, jax 0.9.1): a
    ``jax.Array`` whose sharded dim does not divide its mesh-axis product
    cannot be constructed at all — ``device_put`` raises
    ``IndivisibleError``.  So SlabIO is never HANDED such an operand on
    the write path (there is nothing to pad), and on the read path it
    could not RETURN one either: padding the read and trimming would
    only replace this message with JAX's, at the same refusal.  That also
    settles the audit's item 5 — ``_MpiHostBackend``'s absent check is
    not a capability difference, because the case it would accept cannot
    be expressed.

    A caller who wants a padded extent asks for the padded SHAPE, which
    is a legitimate request and needs no other argument.
    """
    divs = _shard_divisors(
        axis_count_per_dim=axis_count_per_dim, axis_flat=axis_flat,
        mesh_shape=mesh_shape, ndim=len(tuple(shape)))
    for d, size in enumerate(tuple(int(s) for s in shape)):
        authenticate_padded_axis(
            size, size, divs[d], name=f"{op} {name!r} dimension {d}")


# ---------------------------------------------------------------------------
# Module-level shard_map kernel factories (read / write)
# ---------------------------------------------------------------------------
#
# A jit'd shard_map per ``(mesh, sharding, mesh_shape, axis layout,
# dtype/shape)`` signature.  Caching at module scope means all
# ``_FfiBackend`` instances share one cache — re-opening the same file,
# or opening any file with a matching FFI signature, reuses the compile.
# The closure is built INSIDE the cached factory so its Python ``id()``
# is stable per cache entry (vs ``functools.partial``, which constructs
# a fresh wrapper each call and defeats JAX's trace-cache identity test).
#
# ``ctx_handle`` and ``ds_id`` are NOT in that signature: they travel as
# a runtime ``(2,)`` int64 buffer (``ffi.io.handle_vector``), so one
# compiled module serves every file, every dataset and every process.
#
# They used to be FFI Attrs, which are baked into the HLO.  ctx_handle is
# a heap address, so the module differed in EVERY PROCESS and the JAX
# persistent compile cache could never hit one — it wrote a fresh entry
# every run, forever.  MEASURED 2026-08-07, byte-identical workload into
# a private cache dir: ``jit__per_rank`` entries went 4 -> 8 -> 12 across
# three runs while a plain ``jax.jit`` control stayed at 1, and the
# shared ``$SCRATCH/lorrax_jax_cache/np1`` had accumulated 6813 such dead
# entries out of 14443 (47%, 27 MB, growing without bound).  The HLO diff
# between two processes was a single token: ``ctx_handle = 56960080`` vs
# ``58537408``.  ds_id moved out with it because as an Attr it forked a
# module per (file, dataset) pair, so the module count scaled with the
# deck rather than with the geometry.
#
# The C++ side reads both out of the buffer at the top of ReadDispatch /
# WriteDispatch (one 16-byte D2H copy, alongside the two already there
# for offset/valid_shape).  Changing one side without the other is a hard
# FFI signature mismatch at the first call — they land together.

def _get_read_sm(mesh, partition_spec, *,
                 mesh_shape, axis_count_per_dim, axis_flat, out_struct):
    """One H5Dread per rank into the donated destination (handler ABI 7).
    Returns a jit'd shard_map; identity-stable via lru_cache so JAX's trace
    cache hits on repeat invocation.  ``out_struct`` is the rank's block."""
    return _read_sm_cached(mesh, partition_spec, mesh_shape=mesh_shape,
                           axis_count_per_dim=axis_count_per_dim,
                           axis_flat=axis_flat)


@functools.lru_cache(maxsize=None)
def _read_sm_cached(mesh, partition_spec, *, mesh_shape, axis_count_per_dim,
                    axis_flat):
    from ffi.io import ffi_read_call

    def _per_rank(dst_local):
        return ffi_read_call(
            dst_local, mesh_shape=mesh_shape,
            axis_count_per_dim=axis_count_per_dim, axis_flat=axis_flat)
    sm_bare = shard_map(
        _per_rank, mesh=mesh, in_specs=(partition_spec,), out_specs=partition_spec,
        check_vma=False)
    return jax.jit(sm_bare, donate_argnums=(0,))


#: Per-rank local byte ceiling below which read destinations are allocated via
#: fresh per-shard ``device_put_process_tiles`` (zero XLA compiles, fresh
#: donatable device buffers) instead of compiling a dedicated zero-fill kernel.
_DEST_HOST_ZERO_BYTES = 4 << 20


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
    if local_bytes <= _DEST_HOST_ZERO_BYTES:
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
    return _read_multi_sm_cached(
        mesh, partition_spec, mesh_shape=mesh_shape,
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
    key = (sm, *((tuple(a.shape), a.dtype, a.sharding,
                  bool(getattr(a, "weak_type", False))) for a in args))
    with _COMPILED_WRITES_LOCK:
        compiled = _COMPILED_WRITES.get(key)
        if compiled is None:
            compiled = _COMPILED_WRITES[key] = sm.lower(*args).compile()
    return compiled


@functools.lru_cache(maxsize=None)
def _get_write_sm(mesh, in_specs, *,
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
# Dataset attributes
# ---------------------------------------------------------------------------
# ``create_dataset(attrs=...)`` used to be DISCARDED here, with a
# ``warnings.warn`` where the write should have been.  That is the
# defect fixed on 2026-08-08, and it was a production one rather than a
# cosmetic one: ``file_io.sigma_output`` stamps ``k_storage="ibz"`` on
# each Σ dataset through exactly this argument, and ``kin_ion``'s reader
# is specified so that a dataset with NO ``k_storage`` attr means stored
# on the full BZ (the back-compat rule that keeps every pre-format file
# readable).  So a wedge cube written through this transport — the only
# transport SlabIO has, and therefore every cluster-written cube — came
# back claiming to be a full-BZ cube with nrk rows, and every k_irr
# consumer indexed full-BZ rows into it.  The warning made that visible
# to nobody: it goes to stderr in the middle of a run's write telemetry,
# and the file it describes is wrong for the rest of its life.
#
# A transport does not get to drop the caller's data and call the
# warning a mitigation.  These attrs are written, by the same rank-0
# h5py machinery ``write_attr`` already defers its small datasets to,
# and through the same ``ds.attrs[key] = value`` assignment that the
# host-side writers (``gw.kin_ion_io``, ``sigma_output``'s QSGW
# appender) use — so a stamp written by the FFI transport and the same
# stamp written host-side are the same bytes in the file, not merely
# the same intent.

def _host_attr_value(value):
    """The value h5py is handed, host-side, for one attribute.

    Almost everything passes through UNTOUCHED, and that is the point:
    ``ds.attrs["k_storage"] = "ibz"`` writes a variable-length UTF-8
    string, while ``ds.attrs["k_storage"] = np.asarray("ibz")`` writes a
    fixed-length byte string that reads back as ``b"ibz"`` — and
    :func:`file_io.kin_ion.read_star_map` does ``str(...)`` on what it
    reads, so the second spelling produces the literal ``"b'ibz'"`` and
    refuses the file it just wrote.  A helpful coercion here would be a
    second format.

    Only a device array needs anything done to it, and what it needs is
    the pull to host that ``write_attr``'s drain does for the same
    reason: h5py cannot serialise a ``jax.Array``.
    """
    if isinstance(value, (str, bytes, bool, int, float,
                          np.generic, np.ndarray)):
        return value
    return np.asarray(jax.device_get(value))


def _apply_dataset_attrs(h5, pending) -> None:
    """Stamp ``pending`` — ``[(dataset_name, attrs_dict), …]`` — onto ``h5``.

    ``h5`` is an OPEN ``h5py.File`` in a writable mode; the caller owns
    the open, because on the transport this runs inside the one rank-0
    reopen that also lands the deferred small datasets.

    A name that is not in the file RAISES.  The alternative — skip it,
    the dataset is gone anyway — is the shape of the defect this
    function exists to close: an attr silently not written is a file
    that lies about what it holds, and the stamps that come through
    here are the ones that say whether an array is a wedge or the full
    BZ.  Every caller of ``create_dataset`` creates the dataset in the
    same breath, so a miss here is a transport bug and should read as
    one.
    """
    for name, attrs in pending:
        if name not in h5:
            raise KeyError(
                f"SlabIO: {os.path.basename(h5.filename)} has no dataset "
                f"{name!r} to stamp {sorted(attrs)} onto.  The attrs were "
                f"handed to create_dataset({name!r}, ...), so the dataset "
                f"should exist — refusing to drop them silently, which is "
                f"the defect this path was written to close.")
        ds = h5[name]
        for key, value in attrs.items():
            ds.attrs[key] = _host_attr_value(value)


def _publish_metadata(path, attrs, ds_attrs) -> None:
    """Publish deferred small metadata and the receipt after data close.

    Both transports call this only after closing and releasing their data
    handle successfully. Device metadata is materialized on every rank
    before rank 0 reopens the file; the completion receipt is written last.
    """
    from common.collectives import rank0_transaction
    from .commit_state import open_h5_settled, set_commit_state
    from .hdf5_owner import STACK_H5PY, open_scope

    deferred_hosts, dataset_attr_hosts = [], []

    def materialize():
        deferred_hosts.extend((name, np.asarray(jax.device_get(value)))
                              for name, value in attrs)
        dataset_attr_hosts.extend((name, {
            key: _host_attr_value(value) for key, value in values.items()})
            for name, values in ds_attrs)

    def publish():
        with open_scope(path, STACK_H5PY, "a", where="SlabIO metadata publication"), \
                _journal.op_scope("attr_w", path, stack=_J_H5PY,
                                  mode="a", cnt=(len(attrs), len(ds_attrs))), \
                open_h5_settled(path, "a") as h5:
            for name, host in deferred_hosts:
                if name in h5:
                    del h5[name]
                h5.create_dataset(name, data=host)
            _apply_dataset_attrs(h5, dataset_attr_hosts)
            h5.flush()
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

    def __init__(self, path: str, mesh: Mesh, *, mode: str) -> None:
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
        if mode != "r":
            # Refuse another live context before append metadata changes or
            # mode='w' replaces the inode.  open_file checks again at the
            # collective native-open boundary.
            from ffi.io import assert_writable_open_available
            assert_writable_open_available(path)
            _assert_shared_directory(path)
        # Invalidate an append before MPI-IO can mutate old committed data.
        # A reader checks before opening the collective handle as well.
        from common.collectives import rank0_transaction
        from .commit_state import assert_committed, set_commit_state

        def _preflight_file():
            if mode in ("a", "r") and os.path.exists(path):
                import h5py
                from .hdf5_owner import STACK_H5PY, open_scope
                with open_scope(path, STACK_H5PY, mode,
                                where="SlabIO commit-state preflight"), \
                        open_h5_settled(path, mode) as h5:
                    assert_committed(h5, path=path)
                    if mode == "a":
                        set_commit_state(h5, False)

        rank0_transaction(path, stage="SlabIO.open", write=_preflight_file)
        # mode='w' must REPLACE the inode (rank-0 unlink + barrier,
        # shared with _MpiHostBackend — see _replace_inode_for_write):
        # Lustre layout is fixed at inode create, so H5Fcreate(TRUNC)
        # over an old file silently keeps its stripe count and the
        # MPI_Info striping hints no-op.  Unconditional of `lfs` (audit
        # 2026-07-28, job 7876423 1-stripe evidence).  'a'/'r' keep the
        # existing inode and its layout by design.  Barrier after the
        # rank-0 unlink so all ranks see the inode state before
        # H5Fcreate.
        if mode == "w":
            _replace_inode_for_write(path)
            _barrier("slab_io_ffi_prestripe")
        # Resolve (and validate) the striping policy for the log line.  The C++
        # writer derives the same layout from the world size, or reads the
        # operator's LORRAX_PHDF5_STRIPE_* itself; nothing is exported, since
        # an environment write here raced native getenv (runtime.env_guard).
        _sc, _su = _resolve_striping()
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
        # Replicated record of every dataset's LOGICAL geometry — the
        # thing ``valid_shape`` is derived from.  See _DatasetGeometry.
        self._geom_init()
        # write_attr needs plain h5py (the FFI doesn't expose a
        # collective attr-write path), so we defer attr writes to
        # close() — concurrent h5py + MPI-IO on the same file would
        # corrupt HDF5 metadata.
        self._deferred_attrs: list[tuple[str, object]] = []
        # ``create_dataset(attrs=...)`` rides the SAME deferral, for the
        # same reason and into the same rank-0 reopen: an H5 attribute
        # write is metadata on a file MPI-IO still holds open.  See
        # :func:`_apply_dataset_attrs`.
        self._deferred_ds_attrs: list[tuple[str, dict]] = []
        # Python-level async writer.  ``write_slab`` enqueues a callable
        # here; the ``AsyncDispatcher`` worker pops it and calls
        # ``jax.jit(shard_map(_per_rank))(A).block_until_ready()``.
        # Rationale: XLA's ``ffi::Future`` async mechanism registers the
        # Future with XLA's scheduler but still blocks the caller
        # (Python main thread) of ``jit(...)(A)`` until the Future
        # resolves — i.e. until ``H5Dwrite`` completes.  By doing the
        # jit on a dedicated Python worker thread, we leave the main
        # Python thread free to build the next chunk while the current
        # one is still writing.  One worker per backend (FIFO) ensures
        # every rank dispatches in the same order, which is the MPI-IO
        # collective rendezvous requirement.  See
        # ``reports/session_2026-04-18_async_probe/report.md``.
        # Compiled shard_map cache lives at module level — see
        # ``_get_read_sm`` / ``_get_write_sm``.  Instance no longer
        # carries its own ``_sm_cache``; the module-level lru_cache is
        # shared across all _FfiBackend instances, so re-opening the
        # same (or another) file with matching FFI signature reuses
        # the cached compile.
        # Bound the write-dispatch queue to prevent GPU memory growth
        # across chunks.  Each queued ``_task`` closure captures its
        # input ``A`` (the jax.Array being written) by Python reference
        # — XLA's allocator counts A as live-in-use until the closure
        # runs and returns.  With H5Dwrite at ~11 s per chunk and
        # chunk-compute at ~1-2 s, an unbounded queue grows ~1 task per
        # chunk at steady state: each chunk's A accumulates on GPU and
        # ``bytes_in_use`` rises by ~1 zeta_chunk/rank/chunk until OOM.
        #
        # Total in-flight A-holding at queue-cap K = (K queued +
        # 1 being processed + 1 in main-thread transpose view).
        # Throughput cost vs unbounded is small above K=2; writer is
        # already the bottleneck on typical H5Dwrite rates.
        #
        # Measured at Si 4x4x4 60Ry / 2400c / mem16:
        #   K=0 unbounded: 12.91 → 22.48+ GB / 28 s zeta_fit (OOM-bound)
        #   K=2:           12.91 → 16.47 GB (flat) / 97 s zeta_fit
        #   K=4:           12.91 → 18.50 GB (flat) / 92 s zeta_fit
        # K=2 gives identical throughput to K=4 on this system (writer
        # saturates) while saving 2 × zeta_chunk/rank.
        # This handle's slot in the process's one collective lane
        # (``_CollectiveLane``), not a writer thread of its own.
        self._dispatcher = _LaneSlot()
        # Bytes handed to the writer thread that are not on disk yet.
        # write_slab returns as soon as the task is queued, so the
        # only place that can put a denominator under the flush is the
        # drain — see close().
        self._queued_bytes: int = 0
        # Writes submitted on this handle, and how many of them every rank
        # has agreed are error-free (``_drain_for_read``).  Both advance in
        # program order on every rank, since every write is collective.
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
        # THE ATTRS ARE WRITTEN.  Queued here and landed by
        # :func:`_apply_dataset_attrs` inside close()'s rank-0 reopen,
        # because an H5 attribute write is metadata on a file collective
        # MPI-IO is still holding — the same constraint that put
        # ``write_attr`` on the same queue, and the same rendezvous
        # pays for both.  The record is a COPY: the caller's dict is
        # theirs to mutate between here and close().
        if attrs:
            self._deferred_ds_attrs.append((name, dict(attrs)))
    # ------------------------------------------------------------------
    def write_attr(self, name: str, value) -> None:
        # Deferred to close() to avoid interleaving rank-0 h5py with
        # active MPI-IO on the same file.  Small arrays only; this is
        # not meant for large data.
        self._deferred_attrs.append((name, value))

    # ------------------------------------------------------------------
    def _drain_pending(self) -> int:
        """Block until all queued write tasks finish; return their bytes.

        The byte count is what the drain actually moved, which is the
        numerator the caller needs to turn a duration into a rate.

        Never raises a writer error.  That error is sticky on the dispatcher
        and every rank agrees on it in :meth:`close`: a rank that raised
        here would skip the collectives its peers are still inside
        (``common.async_io`` has the reproduction).
        """
        self._dispatcher.drain()
        nbytes, self._queued_bytes = self._queued_bytes, 0
        return nbytes

    def _drain_for_read(self) -> None:
        """Drain, then agree on the writer error before a read can see its bytes.

        The drain never raises (see :meth:`_drain_pending`), so without this
        a read of a dataset whose write failed on one rank returns the stale
        or unwritten bytes silently until :meth:`close`, and a value derived
        from them can land in another file that commits first.  Every rank
        reaches this point in the same program order (reads are collective),
        and ``_writes_submitted`` advances identically on every rank, so the
        agreement is taken by all ranks or by none.  It is taken once per
        batch of writes followed by a read, not once per read.
        """
        self._drain_pending()
        if self.mode == "r" or self._writes_submitted == self._writes_agreed:
            return
        self._writes_agreed = self._writes_submitted
        from common.collectives import agree_io_error
        agree_io_error(self._dispatcher.error, path=self.path,
                       stage="SlabIO.read_after_write")

    # ------------------------------------------------------------------
    def _introspect_dataset(self, name: str) -> tuple[tuple[int, ...], "np.dtype"]:
        """Return ``(shape, dtype)`` of an existing dataset.

        THROUGH THE FFI — the same library instance that already holds
        this file open (``ffi_loader.phdf5_dataset_geometry``).  Cached so
        repeated lookups for the same name are free.

        WHY THIS IS NOT h5py ANY MORE (2026-08-22).  It used to open
        ``self.path`` a second time with serial h5py while the collective
        handle was live.  That is legal only while BOTH stacks are
        read-only, and ``file_io.hdf5_owner`` refuses it by name — as it
        must — the moment the live FFI handle can write.  A real caller
        walked into exactly that: ``get_dipole_mtxels
        --parallel-transport-out`` held ``parallel_transport.h5``
        ``mode='a'`` and then introspected ``links_ibz``, so every rank
        died on the one-owner refusal AFTER the expensive PT tensor was
        already on disk and BEFORE ``dipole.h5`` was written.  The guard
        was right and the caller was wrong; the repair is to stop needing
        a second library at all.

        OLDER LIBRARIES.  A ``.so`` built before 2026-08-22 exports no
        geometry entry point.  On a read-only handle the h5py introspect
        is still legal, so it is taken, announced ONCE per process and
        counted by the registry.  On a handle that can write there is
        nothing legal to fall back to, so this refuses by name and points
        at the rebuild — which is the same failure as before, with a
        message that names its repair.
        """
        cache = getattr(self, "_introspect_cache", None)
        if cache is None:
            cache = {}
            self._introspect_cache = cache
        if name in cache:
            return cache[name]

        if self._loader.has_phdf5_metadata_api(self._platform()):
            # DRAIN FIRST.  This route is a COLLECTIVE HDF5 operation — it
            # routes through the same cached ``H5Dopen`` ``_ds_id`` uses —
            # where the h5py route below was a local POSIX read.  So it
            # inherits ``_ds_id``'s hazard verbatim: entering HDF5/MPI-IO
            # on this file handle while the asynchronous writer thread is
            # still inside it interleaves MPI's datatype-cache state, and
            # a rank that opens while a peer writes mismatches the
            # collective order.  ``read_slab`` / ``read_slabs`` /
            # ``padded_shape_for`` already drain before reaching here;
            # ``read_whole`` reaches it directly, which is why the drain
            # belongs at THIS choke point rather than at each caller.
            self._drain_pending()
            with _journal.op_scope("attr_r", self.path, stack=_J_FFI,
                                   ds=name, mode=self.mode, handle=self.fh):
                shape, dtype_name = self._loader.phdf5_dataset_geometry(
                    self.fh, name, platform=self._platform())
            got = (tuple(int(s) for s in shape), np.dtype(dtype_name))
            cache[name] = got
            return got

        if self.mode != "r":
            raise RuntimeError(
                f"SlabIO({os.path.basename(self.path)}, mode={self.mode!r}): "
                f"learning the geometry of dataset {name!r} needs either the "
                f"FFI metadata entry points (lrx_phdf5_dataset_geometry, "
                f"added 2026-08-22) or a serial-h5py open of a file this "
                f"handle can WRITE — and the second is refused by "
                f"file_io.hdf5_owner, correctly (audit A1; two HDF5 library "
                f"instances, one file, one of them a writer).\n"
                f"  fix= rebuild the FFI library from this tree "
                f"(src/ffi/cpp/build.sh for the CUDA leg, "
                f"config/perlmutter/build_ffi_host.sh for the host leg), or "
                f"pre-register the geometry on this handle with "
                f"create_dataset({name!r}, shape=..., dtype=...) — which is "
                f"idempotent for an identical existing dataset and is the "
                f"ordering file_io/parallel_transport.py already uses.")

        _announce_legacy_introspect(self.path)
        import h5py

        from .hdf5_owner import STACK_H5PY, open_scope
        # Read-only on both sides, which is the one cross-stack overlap the
        # registry allows.  It is still counted, and it is still the route
        # this method exists to retire.
        with open_scope(self.path, STACK_H5PY, "r",
                        where=f"_FfiBackend._introspect_dataset({name!r})"), \
                _journal.op_scope("attr_r", self.path, stack=_J_H5PY,
                                  ds=name, mode="r", handle=self.fh):
            with open_h5_settled(self.path, "r") as f:
                ds = f[name]
                shape = tuple(int(s) for s in ds.shape)
                dtype = np.dtype(ds.dtype)
        cache[name] = (shape, dtype)
        return shape, dtype

    def _platform(self) -> str | None:
        """Which FFI library owns this handle ("CUDA"/"cpu"), or None.

        Every lifecycle call on a ``PhdfCtx*`` must go through the library
        that allocated it (``ffi.io.platform_for_handle``); the two new
        metadata calls are lifecycle calls like any other.
        """
        from ffi.io import platform_for_handle
        return platform_for_handle(self.fh)

    def read_whole(self, name: str, *, dtype=None):
        """Read a WHOLE small dataset into a host ``np.ndarray``, every rank.

        The rank-0 / scalar entry point.  ``read_slab`` cannot serve a scalar: a
        rank-0 dataspace has no hyperslab to select, and the request is
        refused before it reaches HDF5 ("slab shape must be non-empty").
        Every stamp ``write_attr`` publishes is such a dataset, which is
        why ``gw.qsgw_head.load_parallel_transport_head`` could never read
        its own artifact.

        FOR SCALARS AND SMALL REPLICATED VECTORS.  See
        ``ffi_loader.phdf5_read_whole``; the payload must be O(1) in the
        design envelope because every rank materialises all of it.

        COLLECTIVE in the same sense as :meth:`read_slab`: the geometry
        query behind it is a collective ``H5Dopen``, so every rank calls
        this with the same name, in the same order.  It drains queued
        writes first for the reasons :meth:`read_slab` lists — nothing
        here may enter HDF5 while the writer thread is inside it.
        """
        self._drain_for_read()
        shape, ds_dtype = self._dataset_geom(name)
        want = np.dtype(dtype) if dtype is not None else np.dtype(ds_dtype)
        if not self._loader.has_phdf5_metadata_api(self._platform()):
            # SAME LEGACY ROUTE AS ``_introspect_dataset``, and for the same
            # reason it has one: on a READ-ONLY handle a serial-h5py open is
            # the one cross-stack overlap ``hdf5_owner`` allows, and it is
            # what ``gw.qsgw_head`` was doing on origin/main -- through its
            # own short-lived owner -- when this method did not exist.
            # Refusing here instead would take a path that WORKS today on
            # every deployed .so and break it until a rebuild lands, on the
            # metallic-head route (`sc_head_update = dft_velocity`) every
            # accepted sodium number came through.  A ratchet belongs on the
            # artifact, not on a caller who has no way to satisfy it.
            #
            # On a WRITABLE handle there is still nothing legal to fall back
            # to (two HDF5 instances, one file, one of them a writer -- audit
            # A1), so that arm keeps the refusal and names the rebuild.
            if self.mode != "r":
                raise RuntimeError(
                    f"SlabIO.read_small({name!r}) on "
                    f"SlabIO({os.path.basename(self.path)}, "
                    f"mode={self.mode!r}): the loaded FFI library predates "
                    f"the metadata entry points (lrx_phdf5_read_whole, "
                    f"2026-08-22), and the serial-h5py fallback is legal "
                    f"only while BOTH stacks are read-only -- this handle "
                    f"can write, so file_io.hdf5_owner refuses it, "
                    f"correctly.\n"
                    f"  fix= rebuild the FFI library from this tree "
                    f"(src/ffi/cpp/build.sh for the CUDA leg, "
                    f"config/perlmutter/build_ffi_host.sh for the host leg), "
                    f"or reopen this file mode='r' for the stamp read.")
            _announce_legacy_introspect(self.path)
            import h5py

            from .hdf5_owner import STACK_H5PY, open_scope
            with open_scope(self.path, STACK_H5PY, "r",
                            where=f"_FfiBackend.read_whole({name!r})"), \
                    _journal.op_scope("read", self.path, stack=_J_H5PY,
                                      ds=name, mode="r", handle=self.fh):
                with open_h5_settled(self.path, "r") as f:
                    out = np.asarray(f[name][()])
            return out.astype(want, copy=False) if dtype is not None else out
        # Journaled by ``SlabIO.read_small``, the public entry point — one line
        # per op, as for every other method here.
        return self._loader.phdf5_read_whole(
            self.fh, name, shape=shape, dtype_name=str(want.name),
            platform=self._platform())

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
        shape = tuple(int(v) for v in value.shape)
        ds = self._known_shape(name)
        if ds is None:
            raise ValueError("write_device_scratch needs registered dataset geometry")
        valid = tuple(min(a, b) for a, b in zip(shape, ds))
        mesh_shape = tuple(self.mesh.shape[a] for a in self.mesh.axis_names)

        def call(x, independent):
            counts, flat = _sharding_to_axis_info(x.sharding, len(x.shape))
            sm = _get_write_sm(self.mesh, x.sharding.spec, mesh_shape=mesh_shape,
                               axis_count_per_dim=counts, axis_flat=flat,
                               independent=independent)
            return compiled_new_bytes(_compiled_write(sm, x))

        plan = _write_route(shape, valid, value.sharding.spec,
                            np.dtype(value.dtype).itemsize, self.mesh, ds)
        if plan in (None, "as-is"):
            return call(value, plan == "as-is")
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
        if not isinstance(A, jax.Array):
            # Host data: staged replicated from this process's own copy, once
            # (``_onto_handle_mesh``'s first case without the detour through one
            # device and back to the host).  Dtype as ``jnp.asarray`` gives it.
            host = np.asarray(A)
            canonical = jax.dtypes.canonicalize_dtype(host.dtype)
            if host.dtype != canonical:
                host = host.astype(canonical)
            A = device_put_process_local(host, _replicated_sharding(self.mesh, host.ndim))
        if (not isinstance(A.sharding, NamedSharding)
                or A.sharding.mesh is not self.mesh):
            A = _onto_handle_mesh(A, self.mesh, name)
        axis_count_per_dim, axis_flat = _sharding_to_axis_info(
            A.sharding, A.ndim)
        off, slab_shape, req_gshape = _normalize_slab_request(
            op="write_slab", name=name, offset=offset,
            slab_shape=A.shape, global_shape=global_shape,
            check_bounds=False)
        mesh_shape = tuple(self.mesh.shape[ax] for ax in self.mesh.axis_names)
        _validate_block_divisible(
            op="write_slab", name=name, shape=slab_shape,
            axis_count_per_dim=axis_count_per_dim,
            axis_flat=axis_flat, mesh_shape=mesh_shape)

        # The dataset's LOGICAL extent, in this order of authority:
        #   1. what this handle already created/opened for ``name``;
        #   2. the caller's ``global_shape`` (creating the dataset now);
        #   3. ``A.shape`` (whole-dataset write of a fresh dataset).
        # A caller that states BOTH must agree with the file, or the
        # dataset it thinks it is writing is not the one on disk.
        ds_shape = self._known_shape(name)
        if ds_shape is None:
            ds_shape = req_gshape
            self._drain_pending()
            # The SECOND ensure_dataset site — a write that creates its
            # own dataset.  Journaled like the first: an ``ensure`` is a
            # collective H5Dcreate, i.e. file metadata, and a create this
            # path made is one the reader of the log will otherwise not
            # find any ``create`` line for.
            with _journal.op_scope("create", self.path, stack=_J_FFI,
                                   ds=name,
                                   cnt=tuple(int(s) for s in ds_shape),
                                   mode=self.mode, handle=self.fh):
                ds_id = self._loader.phdf5_ensure_dataset(
                    self.fh, name, tuple(int(s) for s in ds_shape),
                    str(jnp.dtype(A.dtype).name),
                )
            self._ds_ids[name] = ds_id
            self._remember_geom(name, ds_shape, A.dtype)
        elif global_shape is not None and req_gshape != ds_shape:
            raise ValueError(
                f"write_slab {name!r}: global_shape={req_gshape} contradicts "
                f"the dataset's extent {ds_shape}.  global_shape is only "
                f"needed to CREATE a dataset; drop it and SlabIO uses the "
                f"dataset's own shape.")

        vshape = _normalize_valid_shape(
            op="write_slab", name=name, valid_shape=valid_shape,
            slab_shape=slab_shape, offset=off, ds_shape=ds_shape)
        # File order.  Each write leaves as file-order row blocks, written
        # independently, or -- when no bounded way to cut it exists -- as it
        # is, collectively (_file_order_plan says which and why).
        plan = _write_route(A.shape, vshape, A.sharding.spec,
                            jnp.dtype(A.dtype).itemsize, self.mesh, ds_shape)
        if plan is None:
            self._dispatch_write(name, A, off, vshape, ds_shape, mesh_shape,
                                 independent=False, require_finite=require_finite)
            return
        if plan == "as-is":
            self._dispatch_write(name, A, off, vshape, ds_shape, mesh_shape,
                                 independent=True, require_finite=require_finite)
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


        ds_id = self._ds_ids[name]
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
    def padded_shape_for(self, name: str, *, mesh: Mesh, partition_spec: P
                         ) -> tuple[int, ...]:
        """The dataset's shape rounded UP to be shardable by ``partition_spec``.

        What ``SlabIO.read_slab`` uses when the caller omits ``shape``.
        Kept on the backend rather than in ``slab_io.py`` because it needs
        the dataset geometry, which only the backend knows; the rounding
        rule itself is :func:`mesh_divisible_shape`, single-sourced.
        """
        self._drain_for_read()
        ds_shape, _ = self._dataset_geom(name)
        return mesh_divisible_shape(ds_shape, mesh, partition_spec)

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
        as_numpy: bool = False,  # accepted for signature compatibility;
        # the public SlabIO.read_slab handles the numpy conversion.
    ) -> jax.Array:
        mesh = mesh or self.mesh
        # Drain queued writes BEFORE anything in this method touches the
        # file.  Three distinct hazards, all of them silent:
        #
        #  1. Read-after-write ordering.  ``write_slab`` only ENQUEUES; a
        #     read issued before the queue drains sees the pre-write bytes
        #     with no error anywhere.
        #  2. ``ctx->pinned_buf`` is one buffer shared by the writer thread
        #     and this read.  ``ReadImpl`` runs SYNCHRONOUSLY on the XLA
        #     thread and starts with ensure_pinned + memset; on the CUDA
        #     build that is the very buffer an in-flight H5Dwrite is reading
        #     from, and ensure_pinned may free and realloc it underneath.
        #  3. Two threads inside HDF5/MPI-IO on one file handle.  This is
        #     the hazard ``create_dataset`` and ``_ds_id`` already drain for
        #     ("MPI's datatype-cache state on the file handle interleaves"),
        #     and worse for a collective transfer: rank A doing read-then-
        #     write while rank B does write-then-read mismatches the
        #     MPI-IO collective order and hangs.
        #
        # ``_ds_id`` drains too, but only on the first sight of a dataset
        # name — a read of an ALREADY-cached dataset skipped every drain in
        # the method, and ``_introspect_dataset`` (serial h5py on the same
        # path) ran before even that.  One unconditional drain at the top.
        self._drain_for_read()
        ds_shape, ds_dtype = self._dataset_geom(name)
        if shape is None:
            # Symmetry with the allgather backend: callers that don't
            # need padding shouldn't have to compute shape themselves.
            shape = ds_shape
        if dtype is None:
            dtype = ds_dtype
        off, read_shape, _ = _normalize_slab_request(
            op="read_slab", name=name, offset=offset,
            slab_shape=shape, global_shape=None, check_bounds=False)

        # Default: fully replicated.  Caller can provide partition_spec
        # to shard the read.
        if partition_spec is None:
            partition_spec = P(*([None] * len(read_shape)))
        sharding = NamedSharding(mesh, partition_spec)
        axis_count_per_dim, axis_flat = _sharding_to_axis_info(
            sharding, len(read_shape))
        mesh_shape = tuple(mesh.shape[ax] for ax in mesh.axis_names)

        vshape = _normalize_valid_shape(
            op="read_slab", name=name, valid_shape=valid_shape,
            slab_shape=read_shape, offset=off, ds_shape=ds_shape)
        _validate_block_divisible(
            op="read_slab", name=name, shape=read_shape,
            axis_count_per_dim=axis_count_per_dim,
            axis_flat=axis_flat, mesh_shape=mesh_shape)

        plan = _file_order_read_plan(read_shape, vshape, partition_spec,
                                     jnp.dtype(dtype).itemsize, mesh, ds_shape)
        if plan is not None:
            return self._read_file_rows(name, read_shape, dtype, off, vshape,
                                        mesh, partition_spec, plan)

        # Per-rank output shape: divide by the product of the mesh
        # sizes of all axes sharding that dim.
        local_shape = _local_block_shape(read_shape, axis_count_per_dim,
                                         axis_flat, mesh_shape)
        out_struct = jax.ShapeDtypeStruct(local_shape, jnp.dtype(dtype))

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

        _dtype = jnp.dtype(dtype)
        _global_bytes = int(np.prod(read_shape, dtype=np.int64)) * _dtype.itemsize
        _local_bytes = int(np.prod(local_shape, dtype=np.int64)) * _dtype.itemsize
        if _global_bytes == 0:
            return jnp.zeros(read_shape, _dtype, device=sharding)
        # Handler ABI 7: the destination is allocated here and donated; the
        # control is posted under its address (no control operands).
        dst, = _get_destinations(mesh, (partition_spec,), (tuple(read_shape),), (_dtype,))()
        with _large_read_progress(
                self.path, name, global_bytes=_global_bytes,
                local_bytes=_local_bytes) as watch:
            result = _posted(self._platform(), _local_address(dst), "read",
                             (ctx_handle, ds_id, *off, *vshape), lambda: sm(dst))
            watch(result)
        # No wait here: the read handler runs on the XLA thread after this returns, and
        # the next HDF5 entry point of ANY handle waits for it (_CollectiveLane, as the
        # union reads), which closes the three hazards the entry drain above names
        # (read-after-write, the shared pinned buffer, two threads in HDF5).  The lane
        # holds ``result`` until that entry point or until it is ready.
        _LANE.track_read(self._dispatcher, result)
        return result

    def _read_file_rows(self, name, shape, dtype, off, vshape, mesh, spec, plan):
        """Existing read handler on compact file rows, bounded on both hosts.

        No recursive public read: geometry/transaction admission happened at
        the caller, and each native dispatch uses its already owned handle.
        """
        k, rows, lead = plan
        p, n = int(mesh.size), len(shape)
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
        schedule = _piece_schedule(k, vshape, steps, rows)
        j = _piece_counter(mesh)
        with _large_read_progress(self.path, name,
                global_bytes=math.prod(shape) * jnp.dtype(dtype).itemsize,
                local_bytes=math.prod(shape) * jnp.dtype(dtype).itemsize // p) as watch:
            landed = None
            for idx in itertools.product(*(range(0, vshape[a], steps[a]) for a in range(k))):
                idx = tuple(min(i, vshape[a] - steps[a]) for a, i in enumerate(idx))
                for c0 in range(0, vshape[k], rows):
                    real = min(rows, vshape[k] - c0)
                    height = -(-real // p) * p
                    compact = tuple(steps) + (height,) + tuple(vshape[k + 1:])
                    carrier = tuple(steps) + (height,) + tuple(shape[k + 1:])
                    local = list(compact); local[k] //= p
                    read = _get_read_sm(mesh, file_spec, mesh_shape=mesh_shape,
                        axis_count_per_dim=counts, axis_flat=flat,
                        out_struct=jax.ShapeDtypeStruct(tuple(local), jnp.dtype(dtype)))
                    p_off = tuple(off[a] + idx[a] for a in range(k)) + (off[k] + c0,) + tuple(off[k + 1:])
                    valid = tuple(steps) + (real,) + tuple(vshape[k + 1:])
                    if landed is not None:
                        # The next piece's ReadImpl rewrites the shared pinned buffer at
                        # launch: the previous piece must have landed (a host decision).
                        landed.block_until_ready()
                    dst, = _get_destinations(mesh, (file_spec,), (tuple(compact),),
                                             (jnp.dtype(dtype),))()
                    piece = _posted(platform, _local_address(dst), "read",
                                    (*ctl, *p_off, *valid), lambda: read(dst))
                    insert = _file_order_read_insert(mesh, shape, jnp.dtype(dtype),
                        spec, k, compact, carrier, real, schedule)
                    result, j = insert(result, piece, j)
                    landed = result
            if landed is not None:
                watch(landed)
        if landed is not None:
            _LANE.track_read(self._dispatcher, landed)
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
        axis_count_per_dim, axis_flat = _sharding_to_axis_info(sharding, ndim)
        mesh_shape = tuple(mesh.shape[ax] for ax in mesh.axis_names)
        out, batch, rows, global_shape = [None] * len(requests), [], [], {}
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
            plan = _file_order_read_plan(read_shape, vshape, partition_spec,
                                         dtype.itemsize, mesh, ds_shape)
            if plan is not None:
                # read_slab's own route for this request: bounded file rows of
                # a large fully distributed payload (synchronous, the same bytes).
                rows.append((i, name, read_shape, dtype, off, vshape, plan))
            elif math.prod(read_shape) == 0:
                out[i] = jnp.zeros(read_shape, dtype, device=sharding)
            else:
                global_shape[i] = tuple(int(s) for s in read_shape)
                batch.append((i, name, off, vshape, jax.ShapeDtypeStruct(
                    _local_block_shape(read_shape, axis_count_per_dim, axis_flat,
                                       mesh_shape), dtype)))
        for i, name, read_shape, dtype, off, vshape, plan in rows:
            out[i] = self._read_file_rows(name, read_shape, dtype, off, vshape,
                                          mesh, partition_spec, plan)
        aliases, waves = _disjoint_waves(batch)
        platform = self._platform() if waves else None
        for wave in waves:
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
        # Same unconditional drain, for the same three hazards, as
        # :meth:`read_slab` — read-after-write ordering, the shared
        # ``ctx->pinned_buf``, and two threads inside HDF5/MPI-IO on one
        # file handle.  A multi-window read is one collective like any
        # other, so none of them get weaker.
        self._drain_for_read()
        ds_shape, ds_dtype = self._dataset_geom(name)
        slab_shape = tuple(int(s) for s in shape)
        if dtype is None:
            dtype = ds_dtype
        offsets_t, valid_t = _normalize_window_tables(
            name=name, offsets=offsets, valid_shapes=valid_shapes,
            ndim=len(slab_shape))
        # Use the single-slab admission rule for each explicit window.  A
        # valid extent beyond ``shape`` was previously silently truncated by
        # the per-rank counts, while an extent past the file reached H5Dread.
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
    def close(self):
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
        _worker_error: BaseException | None = (
            getattr(self, "_context_error", None) if self.mode != "r" else None)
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
        self._deferred_attrs, self._deferred_ds_attrs = [], []
        if self.mode == "r" and (attrs or ds_attrs) and _worker_error is None:
            _worker_error = RuntimeError(
                "SlabIO mode='r' acquired deferred write metadata; reopen "
                "the artifact with mode='a' before mutating it")
        agree_io_error(_worker_error, path=self.path, stage="SlabIO.data_close")
        # A successful read has no metadata to publish and no completion bit
        # to mutate.  ``mode`` is replicated; rank-local deferred metadata is
        # first turned into the all-rank error above, so this branch cannot
        # make ranks take different collective sequences.
        if self.mode == "r":
            return native_timing
        _publish_metadata(self.path, attrs, ds_attrs)
        return native_timing
