"""Persistent completion receipt for collective artifact mutations (L3).

SlabIO explicitly writes zero before tensor writes: the native provider uses
H5D_FILL_TIME_NEVER, so creation alone cannot initialize the receipt. Legacy
artifacts without this dataset retain
their format-specific checks. This receipt authenticates completion, not physics.
"""
COMMIT_STATE = 'lorrax_io_committed'


def assert_committed(h5, *, path=None):
    """Refuse a readable HDF5 file left inside a collective write transaction."""
    if COMMIT_STATE in h5 and int(h5[COMMIT_STATE][0]) != 1:
        raise ValueError(
            f"GATE io_global_commit: path={path or h5.filename}; "
            "stage=restart read; artifact is not globally committed. "
            "Do not reuse this incomplete artifact; rebuild in a new run directory.")


#: How long a reopen waits out a transiently short size view (``open_h5_settled``).
SETTLE_TIMEOUT_S = 60.0

#: The wait for guard and resume readers (``settle_s=GUARD_SETTLE_S``): paths
#: whose job is to say "unreadable, rebuild" at once.  The stale views measured
#: on Perlmutter scratch cleared in 0.2 s; a file still short after this is
#: treated as unreadable by the caller's own fallback.
GUARD_SETTLE_S = 5.0

#: Keyword arguments refused by name.  A collective (``driver="mpio"``) open
#: retried on the one rank that saw a short size would leave its peers inside
#: the collective H5Fopen; with ``swmr=True`` HDF5 skips the end-of-file check
#: this helper relies on.
_REFUSED_KWARGS = {"driver": ("mpio",), "swmr": (True,)}


def open_h5_settled(path, mode="r", *, settle_s=None, **kwargs):
    """``h5py.File(path, mode)`` for a file another process just committed.

    ``settle_s`` bounds the wait (default ``SETTLE_TIMEOUT_S``); guard and
    resume readers pass ``GUARD_SETTLE_S``.  The helper does not read the
    header or compare sizes itself: it reopens while HDF5's own check in
    ``H5F__super_read`` refuses with "truncated file" (client size + user
    block below the superblock's stored end of file).

    HDF5 refuses an open when the size this client reports is below the end of
    allocation stored in the superblock (``truncated file: eof < stored_eof``),
    before it touches the file. On Frontier Lustre at P=16 over two nodes,
    many ranks reopening a just-closed file at once see that size transiently
    short, at an exact stripe (1 MiB) boundary, on the writer's own node too,
    and NOT monotonically: one open succeeds and the next, milliseconds later,
    is refused (a ``stat`` threshold cannot fence it; ``fsync`` does not
    either). The data is complete: the same file reports its full size again
    at once. So this refusal, and only this one, is retried (each refusal
    logged) with bounded
    backoff; a file that stays short for ``SETTLE_TIMEOUT_S`` is truly
    truncated and an ``OSError`` naming that cause (HDF5's message, the wait
    and the open count) is raised. Every other error is raised at once.

    The superblock's stored end of file is the writer's own size receipt,
    laid down at its last close; HDF5 checks it on every open, so a short
    view never reaches a reader as a file.  Perlmutter scratch shows the same
    view (2026-11-20/22, lane nips3: five runs lost; every refused eof an exact
    1 MiB multiple, a ``zeta_q.h5`` read by ``zeta_loader`` minutes after its
    collective write, on the writer's node and on others).  So THIS is the one
    route for every serial HDF5 open of an existing file in ``src/`` and
    ``services/*/src`` (ζ, the ISDF tensor file's V, W and bank members,
    model and pole files, QP rotations and QP WFN, dipole, kinetic/ionic,
    parallel transport, Σ and BSE outputs, restart and checkpoint files;
    ``tests/test_settled_opens_cpu.py`` holds the line).  Not covered: a
    file created with ``'w'`` (nothing to read back) and the collective
    MPI-IO opens of ``file_io.slab_io``. Prefer one reader
    (``common.collectives.rank0_read``) where a value is replicated.
    """
    import sys
    import time

    import h5py

    for key, bad in _REFUSED_KWARGS.items():
        if key in kwargs and kwargs[key] in bad:
            raise ValueError(
                f"open_h5_settled({path!r}): {key}={kwargs[key]!r} is refused: "
                "the settled open is a serial, one-rank retry (a collective "
                "mpio open retried on one rank deadlocks its peers; swmr skips "
                "HDF5's end-of-file check). Open collectively through "
                "file_io.slab_io.SlabIO instead.")
    limit = SETTLE_TIMEOUT_S if settle_s is None else float(settle_s)
    t0, nap, tries = time.monotonic(), 0.01, 0
    while True:
        try:
            handle = h5py.File(path, mode, **kwargs)
        except OSError as exc:
            if "truncated file" not in str(exc):
                raise
            if time.monotonic() - t0 > limit:
                raise OSError(
                    f"{exc} [open_h5_settled: {path} still reads shorter than the end "
                    f"of file its own superblock records after {tries + 1} opens over "
                    f"{time.monotonic() - t0:.1f} s; the file is truncated (an "
                    f"interrupted writer) or this node's size view of it is stale; "
                    f"do not reuse it: rerun the stage that writes it]") from exc
            tries += 1
            if tries == 1 or tries % 25 == 0:      # the first refusal, then about every 5 s
                print(f"  [open_h5_settled] {path}: refused open {tries} ({exc}); "
                      f"retrying in {nap:.3f} s", file=sys.stderr, flush=True)
            time.sleep(nap)
            nap = min(2 * nap, 0.2)
            continue
        if tries:
            print(f"  [open_h5_settled] {path}: size view settled after {tries} "
                  f"refused open(s), {time.monotonic() - t0:.3f} s", file=sys.stderr, flush=True)
        return handle


def agree_io_refusal(error, *, path, stage):
    """Agree an artifact refusal across ranks without losing its reason.

    ``common.collectives.agree_io_error`` is THE agreement: every rank raises
    when any rank failed, so a rank-local metadata failure can never leave its
    peers alone in a collective. Its gathered receipt is a fixed record that
    keeps only the first 240 characters of the message, and this tree's paths
    routinely spend more than that, so the reason a reader actually needs
    ("artifact is not globally committed") can fall off the end. A rank that
    failed locally therefore raises the agreed receipt WITH its own untruncated
    diagnostic; ranks that only heard about it raise the receipt alone.
    """
    from common.collectives import agree_io_error

    try:
        agree_io_error(error, path=path, stage=stage)
    except RuntimeError as exc:
        if error is None:
            raise ValueError(str(exc)) from exc
        raise ValueError(f"{exc} Local refusal: {error}") from error


def read_commit_state(path):
    """The receipt of the file at ``path``: 1, 0, or ``None`` if it carries none."""
    with open_h5_settled(str(path), "r") as h5:
        if COMMIT_STATE not in h5:
            return None
        return int(h5[COMMIT_STATE][0])


def set_commit_state(h5, committed):
    """Write the small receipt through an already-open serial HDF5 handle."""
    if COMMIT_STATE not in h5:
        h5.create_dataset(COMMIT_STATE, shape=(1,), dtype='int32')
    h5[COMMIT_STATE][0] = int(committed)
    h5.flush()


def create_aligned_h5(path, *, align_bytes: int = 0):
    """Create a fresh serial HDF5 file with optional file-offset alignment.

    Sets ``H5Pset_alignment(align_bytes, align_bytes)`` so datasets at or above
    ``align_bytes`` (e.g. 4 MiB ``wfns/coeffs``) align cleanly to Lustre stripe
    and O_DIRECT boundaries while small metadata objects stay compactly packed.
    """
    import os
    import h5py

    fapl = h5py.h5p.create(h5py.h5p.FILE_ACCESS)
    ab = int(align_bytes)
    if ab > 0:
        fapl.set_alignment(ab, ab)
    fid = h5py.h5f.create(
        os.fsencode(os.fspath(path)), h5py.h5f.ACC_TRUNC, fapl=fapl,
    )
    return h5py.File(fid, "w")


_COMPRESS_THRESHOLD = 4096


def _encode_payload(value):
    """Encode plain Python + NumPy metadata into JSON-safe structured form."""
    import base64
    import zlib
    import numpy as np

    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, bytes):
        return {"__t__": "b", "v": base64.b64encode(value).decode("ascii")}
    if isinstance(value, complex):
        return {"__t__": "c", "r": float(value.real), "i": float(value.imag)}
    if isinstance(value, np.dtype):
        return {"__t__": "dt", "v": value.str}
    if isinstance(value, np.ndarray):
        arr = value if value.ndim == 0 else np.ascontiguousarray(value)
        if arr.dtype == object:
            return {"__t__": "nd_obj", "s": list(arr.shape),
                    "v": [_encode_payload(v) for v in arr.ravel().tolist()]}
        raw = arr.tobytes()
        compressed = len(raw) > _COMPRESS_THRESHOLD
        payload = zlib.compress(raw, level=1) if compressed else raw
        return {
            "__t__": "nd",
            "d": arr.dtype.str,
            "s": list(arr.shape),
            "z": 1 if compressed else 0,
            "v": base64.b64encode(payload).decode("ascii"),
        }
    if isinstance(value, np.generic):
        if isinstance(value, np.bool_):
            return bool(value)
        if isinstance(value, (np.bytes_, np.str_)):
            return _encode_payload(value.item())
        return {
            "__t__": "s",
            "d": value.dtype.str,
            "v": base64.b64encode(np.asarray(value).tobytes()).decode("ascii"),
        }
    if isinstance(value, tuple):
        return {"__t__": "tu", "v": [_encode_payload(v) for v in value]}
    if isinstance(value, list):
        return [_encode_payload(v) for v in value]
    if isinstance(value, dict):
        if "__t__" in value or any(not isinstance(k, str) for k in value):
            return {"__t__": "d",
                    "v": [[_encode_payload(k), _encode_payload(v)]
                          for k, v in value.items()]}
        return {k: _encode_payload(v) for k, v in value.items()}
    raise TypeError(f"rank0_read_payload: unsupported metadata type {type(value).__name__}")


def _decode_payload(value):
    """Invert :func:`_encode_payload` with exact NumPy dtypes and tuples."""
    import base64
    import zlib
    import numpy as np

    if isinstance(value, list):
        return [_decode_payload(v) for v in value]
    if not isinstance(value, dict):
        return value
    tag = value.get("__t__")
    if tag is None:
        return {k: _decode_payload(v) for k, v in value.items()}
    if tag == "b":
        return base64.b64decode(value["v"])
    if tag == "c":
        return complex(value["r"], value["i"])
    if tag == "dt":
        return np.dtype(value["v"])
    if tag == "nd":
        raw = base64.b64decode(value["v"])
        if value["z"]:
            raw = zlib.decompress(raw)
        return np.frombuffer(raw, dtype=np.dtype(value["d"])).reshape(
            tuple(value["s"])).copy()
    if tag == "nd_obj":
        items = [_decode_payload(v) for v in value["v"]]
        out = np.empty(len(items), dtype=object)
        out[:] = items
        return out.reshape(tuple(value["s"]))
    if tag == "s":
        return np.frombuffer(
            base64.b64decode(value["v"]), dtype=np.dtype(value["d"]))[0]
    if tag == "tu":
        return tuple(_decode_payload(v) for v in value["v"])
    if tag == "d":
        return {_decode_payload(k): _decode_payload(v) for k, v in value["v"]}
    raise ValueError(f"rank0_read_payload: unknown tag {tag!r}")


def rank0_read_payload(path, *, stage, read, mesh=None):
    """Run ``read()`` on rank 0 alone and broadcast plain/NumPy metadata to all ranks.

    Built directly on :func:`common.collectives.rank0_read` so P ranks never
    storm Lustre MDS with concurrent serial HDF5 metadata opens.  Must ONLY
    be called from a collective path that every rank reaches in the same order.
    Single-process and emulated-mesh runs call ``read()`` directly with zero
    serialization overhead.
    """
    from common.collectives import (
        _rank_local_io,
        mesh_is_emulated,
        process_count,
        rank0_read,
    )

    if process_count() <= 1 or (mesh is not None and mesh_is_emulated(mesh)):
        with _rank_local_io():
            return read()
    encoded = rank0_read(path, stage=stage, read=lambda: _encode_payload(read()))
    return _decode_payload(encoded)


def agreed_path_exists(
    path,
    *,
    is_file: bool = False,
    lexists: bool = False,
    mesh=None,
) -> bool:
    """Collectively agree on whether ``path`` exists on rank 0.

    Prevents rank-divergent parallel-FS negative-dentry caches from splitting
    ranks across collective boundaries (``SlabIO``, ``barrier``, ``shard_map``).
    """
    import os

    if not path:
        return False
    target = os.fspath(path)

    def _check() -> bool:
        if lexists:
            return bool(os.path.lexists(target))
        if is_file:
            return bool(os.path.isfile(target))
        return bool(os.path.exists(target))

    return bool(rank0_read_payload(
        target, stage="fs.agreed_path_exists", read=_check, mesh=mesh,
    ))


def agreed_path_size(path, *, mesh=None) -> int:
    """Collectively agree on ``os.path.getsize(path)`` on rank 0 (``-1`` if absent)."""
    import os

    if not path:
        return -1
    target = os.fspath(path)

    def _size() -> int:
        try:
            return int(os.path.getsize(target))
        except OSError:
            return -1

    return int(rank0_read_payload(
        target, stage="fs.agreed_path_size", read=_size, mesh=mesh,
    ))


#: Default bytes per round-robin SHA256 chunk in :func:`file_chunk_digests`.
DIGEST_CHUNK_BYTES = 256 << 20


def file_chunk_digests(
    path,
    size: int,
    rank: int,
    world: int,
    *,
    chunk_bytes: int = DIGEST_CHUNK_BYTES,
):
    """Return this process's rows of the per-chunk SHA256 table via ``_slab_io_contig``."""
    from ._slab_io_contig import file_chunk_sha256_rows

    return file_chunk_sha256_rows(
        str(path), int(size), int(rank), int(world), int(chunk_bytes),
    )


# ---------------------------------------------------------------------------
# Lustre striping policy — ONE zero-JAX owner for SlabIO + serial creators
# ---------------------------------------------------------------------------

_STRIPE_COUNT_MIN = 4
_STRIPE_COUNT_MAX = 128
_STRIPE_UNIT_MIN = 1 << 20
_STRIPE_UNIT_MAX = 4 << 20
_MIN_STRIPED_BYTES = 4 << 20

#: Lustre user-space ioctl constants (Linux x86_64 ``linux/lustre/lustre_user.h``).
#: ``O_LOV_DELAY_CREATE = 0100000000 | O_NOCTTY (0x100) | FASYNC (0x2000)``.
_O_LOV_DELAY_CREATE = 0x01002100
_LL_IOC_LOV_SETSTRIPE = 0x4008669A
_LOV_USER_MAGIC_V1 = 0x0BD10BD0


def _default_nranks() -> int:
    import sys
    jax_mod = sys.modules.get("jax")
    if jax_mod is not None:
        return int(jax_mod.process_count())
    return 1


def _stripe_policy(nranks: int) -> tuple[int, int]:
    """``(striping_factor, striping_unit_bytes)`` for a world of ``nranks``.

    Pure function of the rank count — no env, no MPI, no filesystem — matching
    ``stripe_policy_count`` / ``stripe_policy_unit`` in ``ffi/cpp/phdf5/context.cc``.
    """
    n = max(1, int(nranks))
    count = min(max(n, _STRIPE_COUNT_MIN), _STRIPE_COUNT_MAX)
    unit = _STRIPE_UNIT_MIN
    while unit < _STRIPE_UNIT_MAX and 2 * n * n > (
            (unit // _STRIPE_UNIT_MIN) * 32) ** 2:
        unit *= 2
    return count, unit


def _stripe_count(nranks: int | None = None) -> int:
    """Lustre ``striping_factor`` in force: the policy, or the env override."""
    import os
    raw = os.environ.get("LORRAX_PHDF5_STRIPE_COUNT", "").strip()
    if not raw:
        return _stripe_policy(
            _default_nranks() if nranks is None else nranks)[0]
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
    """Lustre ``striping_unit`` in force, in bytes."""
    import os
    raw = os.environ.get("LORRAX_PHDF5_STRIPE_SIZE_FS", "").strip()
    if not raw:
        return _stripe_policy(
            _default_nranks() if nranks is None else nranks)[1]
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
    """Validate operator striping overrides and return ``(count, unit_bytes)``."""
    return _stripe_count(nranks), _stripe_size_bytes(nranks)


def size_aware_stripe_policy(
    nranks: int,
    expected_bytes: int | None = None,
    *,
    min_striped_bytes: int = _MIN_STRIPED_BYTES,
) -> tuple[int, int]:
    """``(stripe_count, stripe_unit_bytes)`` aware of expected file size.

    Honours explicit ``LORRAX_PHDF5_STRIPE_COUNT`` / ``LORRAX_PHDF5_STRIPE_SIZE_FS``
    overrides verbatim (including ``0`` to disable striping).  When the count
    is unset and ``expected_bytes`` is supplied:

    * files below ``min_striped_bytes`` (default 4 MiB) return ``(1, 1 MiB)``
      so small metadata/checkpoint files never waste OST inodes;
    * large files written by low-rank preprocessors (e.g. ``WFNWriter``,
      ``create_bsemat_file``, ``create_epsmat_file``) scale up to 64 stripes
      by size (1 stripe per 64 MiB) so a subsequent high-rank parallel read
      never bottlenecks on a 1-stripe inode;
    * medium files are capped to ``ceil(expected_bytes / unit)`` stripes so a
      12 MiB file never claims 128 OSTs.
    """
    import os
    count = _stripe_count(nranks)
    unit = _stripe_size_bytes(nranks)
    if count == 0:
        return 0, unit
    explicit_count = bool(os.environ.get("LORRAX_PHDF5_STRIPE_COUNT", "").strip())
    explicit_unit = bool(os.environ.get("LORRAX_PHDF5_STRIPE_SIZE_FS", "").strip())
    if explicit_count or expected_bytes is None:
        return count, unit
    nbytes = max(0, int(expected_bytes))
    if nbytes < int(min_striped_bytes):
        return 1, _STRIPE_UNIT_MIN
    size_target = min(64, nbytes // (64 << 20))
    target = max(count, size_target)
    if not explicit_unit and target >= 32:
        unit = max(unit, _STRIPE_UNIT_MAX)
    max_useful = max(1, -(-nbytes // unit))
    count = min(_STRIPE_COUNT_MAX, target, max_useful)
    return int(count), int(unit)


def rank_local_stripe_policy(nranks: int | None = None) -> tuple[int, int]:
    """Return ``(stripe_count, stripe_size)`` for rank-local Lustre scratch files.

    Caps aggregate OST objects across all MPI ranks at ``<= 256`` so Lustre
    MDS/OSS never collapses under rank-local scratch striping:
    ``P <= 64 -> (4, 4 MiB)``, ``P == 128 -> (2, 4 MiB)``, ``P >= 256 -> (1, 4 MiB)``.
    """
    n = max(1, int(_default_nranks() if nranks is None else nranks))
    sc = max(1, min(4, 256 // n))
    return sc, _STRIPE_UNIT_MAX


def _is_lustre_path(path: str, *, mounts=None) -> bool:
    """True when ``path``'s containing mount has fstype ``lustre``."""
    import os
    from .paths import _mount_table, _under
    parent = os.path.dirname(os.path.abspath(os.fspath(path))) or "."
    real = os.path.realpath(parent)
    rows = _mount_table() if mounts is None else tuple(mounts)
    holding = [m for m in rows if _under(real, m[0])]
    if not holding:
        return False
    _point, fstype = max(holding, key=lambda m: len(m[0].rstrip("/")))
    return fstype == "lustre"


def _create_striped_inode_ioctl(path: str, count: int, unit: int) -> bool:
    """Create a 0-byte Lustre inode with ``(count, unit)`` via ``LL_IOC_LOV_SETSTRIPE``."""
    import fcntl
    import os
    import struct
    fd = None
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR | _O_LOV_DELAY_CREATE, 0o666)
        # struct lov_user_md_v1: magic(u32), pattern(u32), object_id(u64),
        # object_seq(u64), stripe_size(u32), stripe_count(u16), stripe_offset(u16).
        lum = struct.pack(
            "<IIQQIHH",
            _LOV_USER_MAGIC_V1, 0, 0, 0, int(unit), int(count), 0xFFFF,
        )
        fcntl.ioctl(fd, _LL_IOC_LOV_SETSTRIPE, lum)
        return True
    except OSError:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
            fd = None
            try:
                os.unlink(path)
            except OSError:
                pass
        return False
    finally:
        if fd is not None:
            os.close(fd)


def prestripe_new_file(
    path,
    *,
    expected_bytes: int | None = None,
    stripe_count: int | None = None,
    stripe_size: int | None = None,
    nranks: int | None = None,
) -> tuple[int, int] | None:
    """Pre-create a fresh Lustre-striped inode before serial ``h5py.File(path, 'w')``.

    A Lustre stripe layout is immutable after inode creation: rank-0 ``h5py.File(..., 'w')``
    without pre-striping lands on the directory's 1-stripe default, capping every later
    collective ``SlabIO(mode='a'|'r')`` at ``cb_nodes = 1``.  Calling this before
    ``h5py.File(path, 'w')`` unlinks any stale inode and creates an empty striped inode
    which ``H5F_ACC_TRUNC`` then truncates in place while preserving its stripe layout.

    No-op (returns ``None``) outside Lustre, or when striping is disabled (``count == 0``).
    Uses the native Linux Lustre ioctl first (zero fork/exec; works in containers without
    ``lfs``) and falls back to ``lfs setstripe`` when present.
    """
    import os
    import shutil
    import subprocess
    from common.log import get_logger, message as log_message

    target = os.fspath(path)
    parent = os.path.dirname(os.path.abspath(target)) or "."
    if not os.path.isdir(parent) or not _is_lustre_path(target):
        return None
    if stripe_count is None:
        ranks = _default_nranks() if nranks is None else int(nranks)
        count, unit = size_aware_stripe_policy(ranks, expected_bytes)
    else:
        count = int(stripe_count)
        unit = int(_STRIPE_UNIT_MAX if stripe_size is None else stripe_size)
    if count <= 0:
        return None
    if os.path.lexists(target):
        os.unlink(target)
    if _create_striped_inode_ioctl(target, count, unit):
        return count, unit
    if count == 1:
        return 1, unit
    if shutil.which("lfs"):
        done = subprocess.run(
            ["lfs", "setstripe", "-c", str(count), "-S", str(unit), target],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=False,
        )
        if done.returncode == 0:
            return count, unit
        get_logger(__name__).warning(
            f"[slab_io] lfs setstripe -c {count} -S {unit} failed for {target} "
            f"(rc {done.returncode}): {done.stderr.decode(errors='replace').strip()[:200]}; "
            "default layout",
            extra=log_message("slabio_lfs_setstripe_failed"),
        )
    return None
