"""Canonical restart-state I/O for GW/BSE workflows."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import jax
import numpy as np

from common.collectives import rank0_read, rank0_transaction
from common.log import get_logger
from runtime.padding import (
    authenticate_padded_axis,
    mesh_divisor,
    padded_axis,
)
from .commit_state import open_h5_settled, set_commit_state


log = get_logger(__name__)

RESTART_LOGICAL_SHAPE_ATTR = "restart_logical_shape"
RESTART_CARRIER_SHAPE_ATTR = "restart_carrier_shape"
RESTART_PADDED_AXES_ATTR = "restart_padded_axes"
BAND_WINDOW_SCHEMA_DATASET = "band_window_schema"
BAND_WINDOW_SCHEMA_VERSION = 2
BAND_WINDOW_CARRIER_DATASET = "band_window_carrier"
ZETA_FIT_WINDOWS_DATASET = "zeta_fit_windows"
CHARGE_ZETA_IDENTITY_DATASET = "charge_zeta_identity"
# Copy of the paired v_q_bispinor.h5 generation receipt (bispinor runs only).
BISPINOR_V_RECEIPT_DATASET = "bispinor_v_receipt"
TANGENTIAL_MEMBER_DATASET = "tangential_member"
_TANGENTIAL_MEMBER_FIELDS = ("path", "schema", "digest", "iteration_id")


def _member_dataset(h5):
    """The bundle's model-member dataset under its current or old name (runtime.renames), or None."""
    from runtime.renames import disk_name, disk_names
    present = next((name for name in disk_names(TANGENTIAL_MEMBER_DATASET) if name in h5), None)
    if present is not None:
        disk_name(present)              # an old spelling is noted once
    return present


class TangentialMemberMissing(ValueError):
    """No member in a committed bundle; the caller may construct it once."""

    status = "missing"

    def __init__(self, reason):
        self.reason = reason
        super().__init__(reason)


class TangentialMemberRefused(ValueError):
    """Existing member is incompatible or corrupt; never rebuild in place."""

    status = "refused"

    def __init__(self, reason):
        self.reason = reason
        super().__init__(f"{reason}; never overwrite this member; run against "
                         "a copy of the bundle (restart=true)")


def _tangential_member_record(values):
    """Authenticate the small, ordered restart membership receipt."""
    raw = np.asarray(values)
    if raw.shape != (4,) or raw.dtype.kind not in ("S", "U", "O"):
        raise ValueError("GATE tangential_member: expected four UTF-8 strings")
    decoded = []
    for value in raw.tolist():
        if isinstance(value, bytes):
            value = value.decode("utf-8")
        if not isinstance(value, str) or not value or "\x00" in value:
            raise ValueError("GATE tangential_member: empty or invalid field")
        decoded.append(value)
    record = dict(zip(_TANGENTIAL_MEMBER_FIELDS, decoded))
    if Path(record["path"]).is_absolute() or record["path"] == ".":
        raise ValueError("GATE tangential_member: member path must be relative")
    digest = record["digest"]
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("GATE tangential_member: digest must be a SHA256 hex string")
    return record


def register_tangential_restart_member(
        restart_path, model_path, *, expected_identity, mesh_xy, capacity=None):
    """Register an authenticated immutable model after its construction.

    Parameters
    ----------
    restart_path, model_path : path-like
        Existing restart bundle and completed model. Only a relative path,
        schema, SHA256 digest and iteration ID enter the restart bundle.
    expected_identity : dict
        Current SC identity passed unchanged to the model's validator.
    mesh_xy : jax.sharding.Mesh
        Current named mesh; every rank participates in validation/transaction.
    capacity : CapacityLedger, optional
        Same map ledger with bound caller lifetimes; required for payload
        authentication. Metadata-only validation cannot register a member.

    Returns
    -------
    dict
        Immutable member receipt. Registering the same receipt is idempotent;
        changing it requires a new restart bundle. No model data are appended.
    """
    from .commit_state import assert_committed
    from .tangential_store import validate_tangential_model

    restart_path = Path(restart_path).resolve()
    model_path = Path(model_path).resolve()
    member = {}

    def _validate():
        if model_path == restart_path:
            raise ValueError("GATE tangential_member: model must be a separate file")
        header = validate_tangential_model(
            model_path, expected_identity=expected_identity, mesh_xy=mesh_xy,
            **({"capacity":capacity} if capacity is not None else {}))
        if header.get("validation_receipt", {}).get("status") == "NOT_MEASURED":
            raise ValueError("GATE tangential_member: payload authentication requires capacity")
        member.update(_tangential_member_record([
            os.path.relpath(model_path, restart_path.parent), header["schema"],
            header["digest"], header["identity"]["iteration_id"]]))

    def _write():
        # r+ cannot accidentally create a missing restart. Model validation
        # has released its handle before this metadata-only transaction.
        with open_h5_settled(restart_path, "r+") as h5:
            assert_committed(h5, path=restart_path)
            present = _member_dataset(h5)
            if present is not None:
                existing = _tangential_member_record(h5[present][()])
                if existing != member:
                    raise ValueError(
                        "GATE tangential_member: immutable member replacement "
                        "refused; use a new restart bundle for this SC map")
                return
            set_commit_state(h5, False)
            h5.create_dataset(
                TANGENTIAL_MEMBER_DATASET,
                data=np.asarray([member[k].encode("utf-8")
                                 for k in _TANGENTIAL_MEMBER_FIELDS], dtype="S"))
            set_commit_state(h5, True)

    rank0_transaction(restart_path, stage="restart.tangential_member",
                      validate=_validate, write=_write)
    return member


def read_tangential_restart_member(
        restart_path, *, expected_identity, mesh_xy, capacity=None,
        return_header=False):
    """Authenticate current-map membership without expanding factors into W.

    Parameters
    ----------
    restart_path : path-like
        Restart bundle containing the immutable member receipt.
    expected_identity : dict
        Current SC identity, authenticated by the model format owner.
    mesh_xy : jax.sharding.Mesh
        Current named mesh passed to the model validator on every rank.
    capacity : CapacityLedger, optional
        Same map ledger with bound caller lifetimes; required to authenticate
        payload bytes before accepting the linked digest.
    return_header : bool, optional
        Return (member, header) from the SAME validation when True. The
        default remains the four-string member dictionary.

    Returns
    -------
    dict or tuple of (dict, dict)
        Present: relative path, schema, digest and iteration ID, optionally
        paired with the already-authenticated header. No second validation.

    Raises
    ------
    TangentialMemberMissing
        status="missing": no member in an existing committed bundle. The
        caller may construct/register once in that bundle.
    TangentialMemberRefused
        status="refused": incomplete, malformed, missing linked payload,
        identity/recipe/gate mismatch or corrupt payload. ``reason`` preserves
        the exact validator diagnostic. Never classified as missing, and
        never permission to replace an immutable member.
    """
    from .commit_state import assert_committed
    from .tangential_store import validate_tangential_model

    try:
        # Rank 0 reads the committed bundle's membership metadata once and
        # broadcasts the agreed record to all ranks before the validator enters
        # its collective payload digest (no P-way Lustre MDS storm).
        restart_path = Path(restart_path).absolute()

        def _read_member():
            resolved = restart_path.resolve()
            try:
                with open_h5_settled(resolved, "r") as h5:
                    assert_committed(h5, path=resolved)
                    present = _member_dataset(h5)
                    if present is None:
                        return None
                    return _tangential_member_record(h5[present][()])
            except TangentialMemberRefused as exc:
                raise ValueError(exc.reason) from exc

        member = rank0_read(
            restart_path, stage="restart.tangential_member/read",
            read=_read_member)
        if member is None:
            raise TangentialMemberMissing("GATE tangential_member: restart has no model member")
        header = validate_tangential_model(
            restart_path.resolve().parent / member["path"],
            expected_identity=expected_identity, mesh_xy=mesh_xy,
            **({"capacity":capacity} if capacity is not None else {}))
        if header.get("validation_receipt", {}).get("status") == "NOT_MEASURED":
            raise ValueError("GATE tangential_member: payload authentication requires capacity")
        linked = {"schema": header["schema"], "digest": header["digest"],
                  "iteration_id": header["identity"]["iteration_id"]}
        for key, value in linked.items():
            if member[key] != value:
                raise ValueError(
                    f"GATE tangential_member: linked {key} changed; "
                    f"got {value!r}, want {member[key]!r}; rebuild the SC bundle")
        return (member, header) if return_header else member
    except (TangentialMemberMissing, TangentialMemberRefused):
        raise
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        raise TangentialMemberRefused(str(exc)) from exc


def _encode_charge_zeta_identity(receipt):
    """Validate and encode the opaque two-string charge-zeta receipt."""
    if receipt is None:
        return None
    if not isinstance(receipt, dict) or set(receipt) != {"scheme", "digest"}:
        raise ValueError(
            "charge_zeta_identity must contain exactly the two strings "
            "'scheme' and 'digest'")
    values = tuple(receipt[key] for key in ("scheme", "digest"))
    if any(not isinstance(value, str) or not value for value in values):
        raise ValueError(
            "charge_zeta_identity scheme and digest must be nonempty strings")
    return np.asarray(values, dtype="S")


def _decode_charge_zeta_identity(value, *, where):
    """Decode a stored receipt without assigning semantics to its strings."""
    raw = np.asarray(value)
    if raw.shape != (2,) or raw.dtype.kind not in ("S", "U", "O"):
        raise ValueError(
            f"{where}: charge-zeta receipt "
            f"{CHARGE_ZETA_IDENTITY_DATASET!r} must be a two-string "
            f"dataset; got shape={raw.shape}, dtype={raw.dtype}")
    out = []
    for item in raw.tolist():
        if isinstance(item, (bytes, np.bytes_)):
            try:
                item = bytes(item).decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError(
                    f"{where}: charge-zeta receipt is not UTF-8") from exc
        if not isinstance(item, str) or not item:
            raise ValueError(
                f"{where}: charge-zeta receipt fields must be nonempty strings")
        out.append(item)
    return {"scheme": out[0], "digest": out[1]}


def _logical_storage_shape(shape, logical_axes, logical_extent, *, where):
    """Return a logical disk shape, refusing a short source carrier.

    ``logical_axes`` are the axes whose on-disk extent is exactly
    ``logical_extent``.  A carrier may be larger because a process mesh padded
    it; it may never be smaller.  The old ``min(source, logical)`` spelling
    silently blessed a short carrier and let SlabIO zero-fill data that the
    producer never supplied.
    """
    source = tuple(int(s) for s in shape)
    extent = int(logical_extent)
    if extent < 0:
        raise ValueError(
            f"{where}: logical extent must be nonnegative; got {extent}.")
    out = list(source)
    normalized = []
    for raw_axis in logical_axes:
        axis = int(raw_axis)
        if axis < 0:
            axis += len(source)
        if not 0 <= axis < len(source):
            raise ValueError(
                f"{where}: logical axis {raw_axis} is outside source shape "
                f"{source}.")
        if axis in normalized:
            raise ValueError(
                f"{where}: logical axis {raw_axis} was declared twice for "
                f"source shape {source}.")
        normalized.append(axis)
        if source[axis] < extent:
            raise ValueError(
                f"{where}: source carrier shape {source} is SHORT on axis "
                f"{axis}: extent {source[axis]} < declared logical extent "
                f"{extent}. Refusing before opening or mutating the restart "
                "file; missing physical rows must never be stored as padding.")
        out[axis] = extent
    return tuple(out)


def _mu_logical_shape(shape, mu_axes, n_rmu_logical, *, where="restart tensor"):
    """On-disk (logical) shape for a μ-padded in-memory array.

    Disk contract (SHARDING_RULES §2): files store the LOGICAL μ extent
    so a restart written at any device count re-reads on any other; the
    in-memory pad (``Meta.n_rmu_padded``, zero rows by construction) is
    re-applied on read via ``runtime.padding.padded_mu_extent``.

    Refuses when any declared μ axis is shorter than the logical extent.
    This check belongs before SlabIO opens: a short source is a producer defect,
    not permission for the reader to invent zero rows.
    """
    return _logical_storage_shape(
        shape, mu_axes, n_rmu_logical, where=where)


def _shape_receipt_attrs(
        carrier_shape, logical_shape, *, axis_receipts=()):
    """Dataset attrs that keep producer carrier and disk shape distinct."""
    attrs = {
        RESTART_CARRIER_SHAPE_ATTR: np.asarray(
            tuple(int(v) for v in carrier_shape), dtype=np.int64),
        RESTART_LOGICAL_SHAPE_ATTR: np.asarray(
            tuple(int(v) for v in logical_shape), dtype=np.int64),
    }
    if axis_receipts:
        attrs[RESTART_PADDED_AXES_ATTR] = np.asarray(
            tuple((int(axis), int(tag.logical), int(tag.carrier),
                   int(tag.divisor))
                  for axis, tag in axis_receipts),
            dtype=np.int64)
    return attrs


def _band_window_receipts(band_slices):
    """Return logical identity plus the producer's padded band carrier.

    The first four edges are already physical indices. ``b4`` is a storage
    edge and may be mesh padded; ``b4_logical`` is the physical loaded top.
    The chi/sigma tops use the same convention as ``Meta``: clipping either
    against the logical loaded top removes only the zero-band carrier tail.
    """
    carrier = tuple(int(getattr(band_slices, f"b{i}")) for i in range(5))
    logical_top = int(getattr(band_slices, "b4_logical", 0) or carrier[4])
    if not carrier[0] <= carrier[1] <= carrier[2] <= carrier[3] <= logical_top:
        raise ValueError(
            "write_restart_state_to_h5: invalid logical band window "
            f"{carrier[:4] + (logical_top,)} derived from carrier {carrier}.")
    if logical_top > carrier[4]:
        raise ValueError(
            "write_restart_state_to_h5: logical loaded-band top "
            f"{logical_top} exceeds carrier top {carrier[4]}.")
    logical = carrier[:4] + (logical_top,)
    split = (
        min(int(getattr(band_slices, "b4_chi", carrier[4])), logical_top),
        min(int(getattr(band_slices, "b4_sigma", carrier[4])), logical_top),
    )
    if min(split) < carrier[2] or max(split) != logical_top:
        raise ValueError(
            "write_restart_state_to_h5: logical chi/Sigma tops "
            f"{split} are inconsistent with band window {logical}.")
    return logical, carrier, split


def _loaded_band_axis(logical: int, mesh_or_divisor):
    """Canonical receipt shared by every persistent restart band dataset."""
    shape = getattr(mesh_or_divisor, "shape", {})
    if "x" in shape and "y" in shape:
        from common.wfn_layout import PSI_MUN_SPEC, PSI_NMU_SPEC
        return padded_axis(
            int(logical), mesh_or_divisor, name="restart loaded-band carrier",
            specs=((PSI_NMU_SPEC, 1), (PSI_MUN_SPEC, 3)))
    return padded_axis(
        int(logical), mesh_divisor(mesh_or_divisor),
        name="restart loaded-band carrier")


def _validate_shape_receipt(name, ds) -> None:
    """Refuse an authenticated dataset whose stored shape changed."""
    if RESTART_LOGICAL_SHAPE_ATTR not in ds.attrs:
        return
    stamped = tuple(int(v) for v in np.asarray(
        ds.attrs[RESTART_LOGICAL_SHAPE_ATTR]).reshape(-1))
    actual = tuple(int(v) for v in ds.shape)
    if stamped != actual:
        raise ValueError(
            f"Restart dataset {name!r}: stamped logical storage shape "
            f"{stamped} does not match actual dataset shape {actual}. The file "
            "is torn or hand-edited; regenerate it with restart=false.")
    if RESTART_CARRIER_SHAPE_ATTR not in ds.attrs:
        raise ValueError(
            f"Restart dataset {name!r} has a logical storage receipt but no "
            f"{RESTART_CARRIER_SHAPE_ATTR!r}. The authenticated receipt is "
            "partial; regenerate the file with restart=false.")
    carrier = tuple(int(v) for v in np.asarray(
        ds.attrs[RESTART_CARRIER_SHAPE_ATTR]).reshape(-1))
    if len(carrier) != len(actual) or any(
            c < s for c, s in zip(carrier, actual)):
        raise ValueError(
            f"Restart dataset {name!r}: producer carrier receipt "
            f"{carrier} cannot cover logical storage shape {actual}. The "
            "file is internally inconsistent.")
    if RESTART_PADDED_AXES_ATTR not in ds.attrs:
        return
    receipts = np.asarray(ds.attrs[RESTART_PADDED_AXES_ATTR], dtype=np.int64)
    if receipts.ndim != 2 or receipts.shape[1] != 4:
        raise ValueError(
            f"Restart dataset {name!r}: {RESTART_PADDED_AXES_ATTR!r} must "
            f"have shape (n,4); got {receipts.shape}.")
    seen = set()
    for raw_axis, logical, carried, divisor in receipts.tolist():
        axis = int(raw_axis)
        if not 0 <= axis < len(actual) or axis in seen:
            raise ValueError(
                f"Restart dataset {name!r}: invalid or repeated padded axis "
                f"{axis} in {RESTART_PADDED_AXES_ATTR!r}.")
        seen.add(axis)
        tag = authenticate_padded_axis(
            int(logical), int(carried), int(divisor),
            name=f"Restart dataset {name!r} axis {axis}")
        if actual[axis] != tag.logical or carrier[axis] != tag.carrier:
            raise ValueError(
                f"Restart dataset {name!r}: padded-axis receipt for axis "
                f"{axis} declares logical/carrier "
                f"{tag.logical}/{tag.carrier}, but dataset/carrier shapes "
                f"declare {actual[axis]}/{carrier[axis]}.")


def _restart_write_log_on() -> bool:
    """Rank-0 owner for debug-only per-dataset storage telemetry.

    Large writes can take long enough that this detail is valuable while
    diagnosing a run.  It is nevertheless storage-library chatter rather
    than a physics result, so production mode stays quiet and the driver's
    one debug switch restores it.
    """
    from runtime import debug_print_enabled
    return debug_print_enabled() and jax.process_index() == 0


def _log_restart_write(name, shape, dtype, dt) -> None:
    """One ``[restart_write]`` line for a dataset handed to the writer.

    Single implementation on purpose: the AF.4c line format is
    load-bearing for log diagnosis, and this module used to carry four
    hand-synced copies of it (audit 2026-07-28; QUALITY_PATTERNS #3).
    Emitted by the rank-zero owner selected by
    :func:`_restart_write_log_on` when driver debug printing is enabled.

    ``dt`` is the CALLER's elapsed time, and SlabIO's write path returns
    as soon as the tile is queued on its writer thread — so ``dt`` is the
    enqueue, not the transfer, and this line must not present it as one.
    It used to print ``nb/dt`` as a bandwidth, which reports thousands of
    MB/s for a dispatch that has moved nothing.  Worse, the flush it hid
    did not vanish: ``create_dataset`` drains the writer before H5Dcreate
    (the MPI datatype-cache interleave), so each dataset's ``dt`` is
    mostly the PREVIOUS dataset's transfer, and a multi-GB tensor's write
    surfaced against the scalar or header array logged after it, at an
    apparent 0 MB/s.  Both halves of that read as a writer pathology and
    neither is one.  So the size and the rate come from the
    ``SlabIO.close`` drain line, which is the first moment any of the
    bytes are on disk, and ``dt`` is reported here named for what it is.
    """
    if not _restart_write_log_on():
        return
    nb = int(np.prod(shape)) * int(np.dtype(dtype).itemsize)
    log.debug(f"  [restart_write] {name} {tuple(int(v) for v in shape)}"
              f" {nb / 1e9:.2f} GB QUEUED in {dt:.1f} s"
              f" (transfer time and rate: see the SlabIO.close drain line)")


# ---------------------------------------------------------------------------
# Coulomb-kernel policy stamp
# ---------------------------------------------------------------------------
#
# THE DEFECT THIS CLOSES.  The restart file records ``V_ready``, the band
# window, ``n_rmu``, the k-grid, the q-set symmetry tables and the centroid
# md5s — and, until this stamp, NOTHING about the Coulomb kernel.  A
# ``restart = true`` run reuses ``V_qmunu`` verbatim and never re-runs
# ``compute_V_q`` (``gw_init.py``'s restart branch), so ANY change of
# averaging policy — ``mc_average_vcoul_body``, the mini-BZ placement, the
# bare-Coulomb cutoff, the BGW vcoul overlay — is inherited silently by
# every existing restart, with every current guard passing.  This is the
# same defect class as the band-window bug the file's own comments cite
# (job 7874375: window-70 tensors reused at window 80 gave a QP gap of
# -135 eV while every stage reported success).
#
# It is a WARNING, not a refusal, and the asymmetry is deliberate.  The
# band window changes what the tensors are INDEXED by, so reusing them is
# wrong with no way to be right.  A Coulomb-policy change makes the stored
# V a legitimate tensor built under a different convention — sometimes
# exactly what the operator wants (re-scoring an old restart against a new
# Sigma path), sometimes a silent physics change.  The failure to remove is
# the SILENCE, so the stamp is loud and the decision stays the operator's.
#
# Files written before the stamp read as legacy and get one line saying so,
# because "no stamp" and "a stamp that matches" are different facts and a
# reader that conflates them has re-created the original defect one level up.

COULOMB_POLICY_DATASET = "coulomb_policy"
COULOMB_POLICY_VERSION = 2

#: The keys stamped, in order.  Anything that changes ``v(q+G)``, the ISDF
#: fitting cutoff/solver, or where its mini-BZ average lands belongs here.
COULOMB_POLICY_KEYS = (
    "sys_dim",
    "bare_coulomb_cutoff",
    "screened_coulomb_cutoff",
    "zeta_cutoff",
    "zeta_rcond",
    "charge_zeta_solve",
    "mc_average_vcoul_body",
    "mc_average_placement",
    "mc_average_placement_vcoul",
    "head_minibz_average",
    "use_bgw_vcoul",
    "bgw_vcoul_sha256",
    "tt_head_correction",
)

# Policy keys introduced after legacy bundles whose canonical "unset" value is "".
# Treating "<absent>" == "" preserves 100% compatibility with existing bundles
# when the new knob is not active.
_LEGACY_EMPTY_COULOMB_KEYS = frozenset({"screened_coulomb_cutoff"})

_FILE_SHA256_CACHE: dict[tuple[str, int, int], str] = {}
_FILE_SHA256_CACHE_MAX = 128


def file_content_sha256(path, *, chunk_bytes: int = 1 << 20) -> str:
    """Return hex SHA-256 of ``path``'s bytes, or ``""`` when ``path`` is empty/absent."""
    if path is None:
        return ""
    raw = str(path).strip()
    if not raw:
        return ""
    try:
        resolved = os.path.realpath(raw)
        st = os.stat(resolved)
    except OSError:
        return f"missing:{raw}"
    if not os.path.isfile(resolved):
        return f"missing:{raw}"
    key = (resolved, int(st.st_size), int(getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9))))
    hit = _FILE_SHA256_CACHE.get(key)
    if hit is not None:
        return hit
    h = hashlib.sha256()
    with open(resolved, "rb") as fh:
        while True:
            blk = fh.read(int(chunk_bytes))
            if not blk:
                break
            h.update(blk)
    digest = h.hexdigest()
    if len(_FILE_SHA256_CACHE) >= _FILE_SHA256_CACHE_MAX:
        _FILE_SHA256_CACHE.pop(next(iter(_FILE_SHA256_CACHE)))
    _FILE_SHA256_CACHE[key] = digest
    return digest


def _array_sha256(arr) -> str:
    """Deterministic SHA-256 of an array's shape, dtype, and contiguous bytes."""
    if arr is None:
        return ""
    a = np.ascontiguousarray(np.asarray(arr))
    h = hashlib.sha256()
    h.update(f"{tuple(int(s) for s in a.shape)}:{a.dtype.str}:".encode("ascii"))
    h.update(a.tobytes())
    return h.hexdigest()


def _policy_scalar(v) -> str:
    if v is None:
        return ""
    if hasattr(v, "value"):
        v = v.value
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return repr(float(v))
    return str(v)


def _normalize_screened_coulomb_cutoff(scr, bare=None) -> str:
    """Canonical policy value for ``screened_coulomb_cutoff``.

    Returns ``""`` when unset or equal to ``bare_coulomb_cutoff`` (within 1e-12 Ry),
    else ``f"{float(scr):.12g}"`` so legacy bundles (where the key is absent)
    remain 100% compatible with default runs.
    """
    if scr is None:
        return ""
    if isinstance(scr, str):
        s = scr.strip()
        if not s:
            return ""
        try:
            scr_f = float(s)
        except ValueError:
            return s
    else:
        scr_f = float(scr)
    if not math.isfinite(scr_f):
        return _policy_scalar(scr)
    if bare is not None and not (isinstance(bare, str) and not bare.strip()):
        try:
            bare_f = float(bare)
        except (TypeError, ValueError):
            bare_f = math.nan
        if math.isfinite(bare_f) and abs(scr_f - bare_f) <= 1e-12:
            return ""
    return f"{scr_f:.12g}"


def coulomb_policy_from_config(cfg, meta=None) -> dict:
    """The Coulomb-kernel policy of a running config, as a flat str dict.

    Always computed fresh from live ``(cfg, meta)`` — NEVER copied from a
    restart file on disk.
    """
    if isinstance(cfg, dict):
        bare_d = cfg.get("bare_coulomb_cutoff")
        if bare_d is None and meta is not None:
            bare_d = getattr(meta, "ecutwfc", None)
        out = {}
        for k in COULOMB_POLICY_KEYS:
            if k == "screened_coulomb_cutoff":
                out[k] = _normalize_screened_coulomb_cutoff(cfg.get(k), bare_d)
            else:
                out[k] = _policy_scalar(cfg.get(k))
        return out
    head = getattr(cfg, "head", None)
    backend = getattr(cfg, "backend", None)
    bispinor = bool(getattr(cfg, "bispinor", False) or getattr(cfg, "bispinor_mode", False))
    bare_raw = getattr(head, "bare_coulomb_cutoff", None)
    if bare_raw is None:
        bare_raw = getattr(backend, "bare_coulomb_cutoff", None)
    if bare_raw is None:
        bare_raw = getattr(cfg, "bare_coulomb_cutoff", None)
    bare_for_norm = bare_raw
    if bare_for_norm is None and meta is not None:
        bare_for_norm = getattr(meta, "ecutwfc", None)
    out = {}
    for k in COULOMB_POLICY_KEYS:
        if k == "sys_dim":
            v = getattr(meta, "sys_dim", None) if meta is not None else None
            if v is None:
                v = getattr(cfg, "sys_dim", None)
        elif k == "screened_coulomb_cutoff":
            scr_raw = getattr(head, k, None)
            if scr_raw is None:
                scr_raw = getattr(backend, k, None)
            if scr_raw is None:
                scr_raw = getattr(cfg, k, None)
            out[k] = _normalize_screened_coulomb_cutoff(scr_raw, bare_for_norm)
            continue
        elif k == "bgw_vcoul_sha256":
            use_bgw = bool(getattr(head, "use_bgw_vcoul", False))
            bgw_path = getattr(head, "bgw_vcoul_file", None)
            if use_bgw and bgw_path:
                v = file_content_sha256(bgw_path)
            else:
                v = ""
        elif k == "zeta_rcond":
            v = getattr(backend, "zeta_rcond", None)
            if v is None:
                v = getattr(cfg, "zeta_rcond", None)
            if v is None:
                v = getattr(head, "zeta_rcond", None)
        elif k == "charge_zeta_solve":
            v = getattr(backend, "charge_zeta_solve", None)
            if v is None:
                v = getattr(cfg, "charge_zeta_solve", None)
            if v is None:
                v = getattr(head, "charge_zeta_solve", None)
        elif k == "tt_head_correction":
            if bispinor:
                v = getattr(head, "tt_head_correction", getattr(cfg, "tt_head_correction", None))
                if v is None:
                    v = getattr(cfg, "bispinor_gw", "")
            else:
                v = ""
        elif k in ("bare_coulomb_cutoff", "zeta_cutoff"):
            v = getattr(head, k, None)
            if v is None:
                v = getattr(backend, k, None)
            if v is None:
                v = getattr(cfg, k, None)
        else:
            v = getattr(head, k, None)
        out[k] = _policy_scalar(v)
    return out


def coulomb_policy_digest(
    cfg,
    meta=None,
    *,
    v_q_sha256: str | None = None,
    v_bispinor_sha256: str | None = None,
) -> dict:
    """Return canonical Coulomb policy block + deterministic SHA-256 digest.

    Always computed from live ``(cfg, meta)`` — NEVER copied from a restart file.
    Output dict is JSON-serializable and human-readable via h5dump:
      ``{"version": 2, "policy": {...}, "policy_str": "v2;...", "policy_sha256": ...,
         "v_q_sha256": ..., "v_bispinor_sha256": ..., "digest": ...}``
    """
    policy = coulomb_policy_from_config(cfg, meta)
    policy_str = format_coulomb_policy(policy)
    policy_sha256 = hashlib.sha256(policy_str.encode("utf-8")).hexdigest()
    vq_s = "" if v_q_sha256 is None else str(v_q_sha256)
    vb_s = "" if v_bispinor_sha256 is None else str(v_bispinor_sha256)
    digest_payload = json.dumps(
        {"policy_sha256": policy_sha256, "v_q_sha256": vq_s, "v_bispinor_sha256": vb_s},
        sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")
    return {
        "version": COULOMB_POLICY_VERSION,
        "policy": policy,
        "policy_str": policy_str,
        "policy_sha256": policy_sha256,
        "v_q_sha256": vq_s,
        "v_bispinor_sha256": vb_s,
        "digest": hashlib.sha256(digest_payload).hexdigest(),
    }


def format_coulomb_policy(policy: dict) -> str:
    """``v2;key=value;...`` — one line, sorted by :data:`COULOMB_POLICY_KEYS`.

    Deliberately a readable string rather than JSON or a pickle: the whole
    point of a provenance stamp is that ``h5dump`` answers the question
    without LORRAX in the loop.
    """
    body = ";".join(
        f"{k}={_policy_scalar(policy.get(k))}" for k in COULOMB_POLICY_KEYS)
    return f"v{COULOMB_POLICY_VERSION};{body}"


def parse_coulomb_policy(raw) -> dict | None:
    """Inverse of :func:`format_coulomb_policy`; ``None`` for an unstamped file.

    Tolerates both ``v1;`` and ``v2;`` strings, unknown keys (newer LORRAX),
    and missing keys (older LORRAX) so comparison reports exact missing keys
    like ``zeta_cutoff=<absent>`` cleanly without crashing.
    """
    if raw is None:
        return None
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", "replace")
    elif isinstance(raw, np.ndarray):
        raw = bytes(raw.tobytes()).decode("utf-8", "replace").rstrip("\x00")
    raw = str(raw).strip()
    if not raw:
        return None
    parts = raw.split(";")
    if parts and parts[0].startswith("v"):
        parts = parts[1:]
    out = {}
    for p in parts:
        if "=" not in p:
            continue
        k, _, v = p.partition("=")
        out[k.strip()] = v.strip()
    return out or None


def compare_coulomb_policy(stamped: dict | None, running: dict) -> list:
    """Return ``[(key, stamped, running), ...]`` for every disagreement.

    Empty list means the file was built under this run's Coulomb policy.
    ``stamped is None`` (legacy file) is NOT a disagreement — it is the
    absence of evidence, and the caller says so in its own words.
    """
    if stamped is None:
        return []
    keys = list(dict.fromkeys(list(stamped.keys()) + list(running.keys())))
    diffs = []
    for k in keys:
        sv = stamped.get(k, "<absent>")
        ev = running.get(k, "<absent>")
        if k in _LEGACY_EMPTY_COULOMB_KEYS:
            sv_cmp = "" if sv in ("<absent>", None) else sv
            ev_cmp = "" if ev in ("<absent>", None) else ev
            if sv_cmp == ev_cmp:
                continue
        if sv != ev:
            diffs.append((k, sv, ev))
    return diffs


# ---------------------------------------------------------------------------
# Unified 7-section ArtifactIdentity provenance schema (Wave 29H / spec_7A)
# ---------------------------------------------------------------------------

ARTIFACT_IDENTITY_DATASET = "artifact_identity_json"
ARTIFACT_IDENTITY_SCHEMA = 1
ARTIFACT_IDENTITY_SECTIONS = (
    "wfn",
    "basis",
    "coulomb",
    "screening",
    "head",
    "occupations",
    "window",
)


def allow_legacy_unstamped(cfg=None) -> bool:
    """True only when legacy unstamped artifacts were explicitly opted into via config or env."""
    if cfg is not None and getattr(cfg, "allow_legacy_unstamped_restart", False):
        return True
    from runtime.env_flags import env_bool
    return env_bool("LORRAX_ALLOW_LEGACY_UNSTAMPED", default=False)


def _canon_json_value(v):
    """Normalize scalars, arrays, Enums, Paths, and containers for deterministic JSON."""
    if v is None or isinstance(v, (bool, int, str)):
        return v
    if hasattr(v, "value") and not isinstance(v, (dict, list, tuple, np.ndarray)):
        return _canon_json_value(v.value)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        f = float(v)
        return None if not math.isfinite(f) else f
    if isinstance(v, Path):
        return str(v)
    if isinstance(v, bytes):
        return v.decode("utf-8", "replace")
    if isinstance(v, np.ndarray):
        if v.size <= 16 and v.dtype.kind in ("i", "u", "b"):
            return [int(x) for x in v.reshape(-1).tolist()]
        return _array_sha256(v)
    if isinstance(v, (list, tuple)):
        return [_canon_json_value(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _canon_json_value(val) for k, val in sorted(v.items(), key=lambda kv: str(kv[0]))}
    return str(v)


def _canonical_json_bytes(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _extract_wfn_section(wfn, cfg, meta, extra: dict) -> dict:
    fp = extra.get("fingerprint")
    scheme = extra.get("scheme", "wfn_fingerprint_v1")
    if fp is None and wfn is not None:
        try:
            from common.parallel_transport import wfn_fingerprint
            fp = wfn_fingerprint(wfn)
        except Exception:
            fp = ""
    kgrid = extra.get("kgrid")
    if kgrid is None:
        kgrid = getattr(meta, "kgrid", None) if meta is not None else None
        if kgrid is None and wfn is not None:
            kgrid = getattr(wfn, "kgrid", None)
    ecutwfc = extra.get("ecutwfc", getattr(wfn, "ecutwfc", None) if wfn is not None else None)
    ecutrho = extra.get("ecutrho", getattr(wfn, "ecutrho", None) if wfn is not None else None)
    fft_grid = extra.get(
        "fft_grid",
        getattr(meta, "fft_grid", None) if meta is not None else (getattr(wfn, "fft_grid", None) if wfn is not None else None),
    )
    nspinor = extra.get("nspinor")
    if nspinor is None:
        nspinor = getattr(meta, "nspinor", None) if meta is not None else (getattr(wfn, "nspinor", None) if wfn is not None else None)
    bispinor = extra.get("bispinor")
    if bispinor is None:
        bispinor = bool(
            (cfg is not None and (getattr(cfg, "bispinor", False) or getattr(cfg, "bispinor_mode", False)))
            or (nspinor is not None and int(nspinor) == 4)
        )
    bvec_sha = extra.get("bvec_sha256")
    if bvec_sha is None:
        bvec = extra.get("bvec")
        if bvec is None and wfn is not None:
            bvec = getattr(wfn, "bvec", None)
        if bvec is None and meta is not None:
            bvec = getattr(meta, "bvec", None)
        bvec_sha = _array_sha256(np.asarray(bvec, dtype=np.float64)) if bvec is not None else ""
    cell_vol = extra.get("cell_volume")
    if cell_vol is None:
        cell_vol = getattr(meta, "cell_volume", None) if meta is not None else None
        if cell_vol is None and wfn is not None:
            cell_vol = getattr(wfn, "celvol", getattr(wfn, "cell_volume", None))
    base = {
        "scheme": str(scheme or ""),
        "fingerprint": str(fp or ""),
        "kgrid": [int(x) for x in kgrid] if kgrid is not None else [],
        "ecutwfc": float(ecutwfc) if ecutwfc is not None else None,
        "ecutrho": float(ecutrho) if ecutrho is not None else None,
        "fft_grid": [int(x) for x in fft_grid] if fft_grid is not None else [],
        "nspinor": int(nspinor) if nspinor is not None else None,
        "bispinor": bool(bispinor),
        "bvec_sha256": str(bvec_sha or ""),
        "cell_volume": float(cell_vol) if cell_vol is not None else None,
    }
    for k, v in extra.items():
        if k not in ("bvec",):
            base[k] = v
    return _canon_json_value(base)


def _extract_basis_section(cfg, meta, extra: dict) -> dict:
    head = getattr(cfg, "head", None) if cfg is not None else None
    backend = getattr(cfg, "backend", None) if cfg is not None else None
    paths = getattr(cfg, "paths", None) if cfg is not None else None
    n_rmu_c = extra.get("n_rmu_charge", getattr(meta, "n_rmu", None) if meta is not None else None)
    cent_md5 = extra.get("centroids_charge_md5")
    if cent_md5 is None and cfg is not None:
        cfile = getattr(paths, "centroids_file", None) or getattr(cfg, "centroids_file", None)
        if cfile:
            cent_md5 = file_content_sha256(cfile)
    n_rmu_t = extra.get("n_rmu_transverse", getattr(meta, "n_rmu_transverse", None) if meta is not None else None)
    cent_t_md5 = extra.get("centroids_transverse_md5")
    if cent_t_md5 is None and cfg is not None:
        ctfile = (
            getattr(paths, "centroids_file_current", None)
            or getattr(cfg, "centroids_file_current", None)
            or getattr(cfg, "centroids_transverse_file", None)
        )
        if ctfile:
            cent_t_md5 = file_content_sha256(ctfile)
    z_cut = extra.get("zeta_cutoff")
    if z_cut is None and cfg is not None:
        z_cut = getattr(head, "zeta_cutoff", None)
        if z_cut is None:
            z_cut = getattr(backend, "zeta_cutoff", getattr(cfg, "zeta_cutoff", None))
    z_rc = extra.get("zeta_rcond")
    if z_rc is None and cfg is not None:
        z_rc = getattr(backend, "zeta_rcond", None)
        if z_rc is None:
            z_rc = getattr(cfg, "zeta_rcond", getattr(head, "zeta_rcond", None))
    z_solve = extra.get("charge_zeta_solve")
    if z_solve is None and cfg is not None:
        z_solve = getattr(backend, "charge_zeta_solve", None)
        if z_solve is None:
            z_solve = getattr(cfg, "charge_zeta_solve", getattr(head, "charge_zeta_solve", None))
    base = {
        "n_rmu_charge": int(n_rmu_c) if n_rmu_c is not None else None,
        "centroids_charge_md5": str(cent_md5 or ""),
        "n_rmu_transverse": int(n_rmu_t) if n_rmu_t is not None else None,
        "centroids_transverse_md5": str(cent_t_md5 or ""),
        "charge_representation": str(extra.get("charge_representation") or ""),
        "zeta_cutoff": _policy_scalar(z_cut),
        "zeta_rcond": _policy_scalar(z_rc),
        "charge_zeta_solve": _policy_scalar(z_solve),
        "zeta_nband": int(extra["zeta_nband"]) if extra.get("zeta_nband") is not None else None,
    }
    for k, v in extra.items():
        base[k] = v
    return _canon_json_value(base)


def _extract_coulomb_section(cfg, meta, extra: dict) -> dict:
    if "coulomb_digest" in extra and isinstance(extra["coulomb_digest"], dict):
        sec = dict(extra["coulomb_digest"])
    else:
        sec = coulomb_policy_digest(
            cfg if cfg is not None else extra.get("policy", {}),
            meta,
            v_q_sha256=extra.get("v_q_sha256"),
            v_bispinor_sha256=extra.get("v_bispinor_sha256"),
        )
    for k, v in extra.items():
        if k not in ("coulomb_digest", "policy"):
            sec[k] = v
    return _canon_json_value(sec)


def _extract_screening_section(cfg, meta, extra: dict) -> dict:
    scr = getattr(cfg, "screening", None) if cfg is not None else None
    mpa = getattr(cfg, "mpa", None) if cfg is not None else None
    cm = extra.get("compute_mode", getattr(cfg, "compute_mode", None) if cfg is not None else None)
    diag = extra.get("screening_diagrams", getattr(scr, "diagrams", None) if scr is not None else None)
    n_poles = extra.get("n_poles", getattr(mpa, "n_poles", None) if mpa is not None else None)
    eta_ev = extra.get("eta_ev", getattr(mpa, "eta_ev", getattr(cfg, "eta_ev", None)) if cfg is not None else None)
    base = {
        "compute_mode": _policy_scalar(cm),
        "screening_diagrams": _policy_scalar(diag),
        "w_series": str(extra.get("w_series") or ""),
        "n_poles": int(n_poles) if n_poles is not None else None,
        "eta_ev": float(eta_ev) if eta_ev is not None else None,
        "recipe_hash": str(extra.get("recipe_hash") or ""),
        "w0_lr_n_z": int(extra["w0_lr_n_z"]) if extra.get("w0_lr_n_z") is not None else None,
    }
    for k, v in extra.items():
        base[k] = v
    return _canon_json_value(base)


def _extract_head_section(cfg, meta, extra: dict, *, mesh=None) -> dict:
    from .dipole import dipole_identity_sha256

    head = getattr(cfg, "head", None) if cfg is not None else None
    paths = getattr(cfg, "paths", None) if cfg is not None else None
    hc = extra.get("head_correction", getattr(head, "correction", None) if head is not None else None)
    hm = extra.get("head_minibz_average", getattr(head, "head_minibz_average", None) if head is not None else None)
    dip_sha = extra.get("dipole_sha256")
    if dip_sha is None and cfg is not None:
        dip_path = (
            getattr(paths, "dipole_file", None)
            or getattr(head, "dipole_file", None)
            or getattr(cfg, "dipole_file", None)
            or getattr(paths, "onebody_file", None)
            or getattr(cfg, "onebody_file", None)
        )
        if dip_path:
            dip_sha = dipole_identity_sha256(
                dip_path, mesh=mesh, collective=(mesh is not None),
            )
    hd_sha = extra.get("head_dense_sha256")
    if hd_sha is None and head is not None:
        hd_path = getattr(head, "dense_file", getattr(head, "head_dense_file", None))
        if hd_path:
            hd_sha = dipole_identity_sha256(
                hd_path, mesh=mesh, collective=(mesh is not None),
            )
    base = {
        "head_correction": _policy_scalar(hc),
        "head_minibz_average": _policy_scalar(hm),
        "dipole_sha256": str(dip_sha or ""),
        "dipole_operator_sig": str(extra.get("dipole_operator_sig") or ""),
        "head_dense_sha256": str(hd_sha or ""),
        "head_model": str(extra.get("head_model") or ""),
        "omega_p_sha256": str(extra.get("omega_p_sha256") or ""),
        "b_p_sha256": str(extra.get("b_p_sha256") or ""),
    }
    if head is not None:
        mhm = str(getattr(head, "metal_head_model", "drude") or "drude").strip().lower()
        if mhm != "drude":
            base["metal_head_model"] = mhm
        for mk in (
            "metal_drude_omega_p_ev",
            "metal_kappa_tf_bohr",
            "drude_gamma0_ev",
            "drude_gamma_width_ev",
        ):
            mv = getattr(head, mk, None)
            if mv is not None:
                # Only stamp non-default metallic overrides/broadenings to preserve
                # legacy insulator digest stability while invalidating on any change.
                if mk in ("metal_drude_omega_p_ev", "metal_kappa_tf_bohr"):
                    base[mk] = _policy_scalar(mv)
                elif mk == "drude_gamma0_ev" and abs(float(mv) - 0.15) > 1.0e-12:
                    base[mk] = _policy_scalar(mv)
                elif mk == "drude_gamma_width_ev" and abs(float(mv) - 10.0) > 1.0e-12:
                    base[mk] = _policy_scalar(mv)
    for k, v in extra.items():
        base[k] = v
    return _canon_json_value(base)


def _extract_occupations_section(cfg, meta, extra: dict) -> dict:
    scr = getattr(cfg, "screening", None) if cfg is not None else None
    occ_b = extra.get("occ_broadening_ev")
    if occ_b is None and cfg is not None:
        occ_b = getattr(scr, "occ_broadening_ev", None)
        if occ_b is None:
            occ_b = getattr(cfg, "occ_broadening_ev", None)
    base = {
        "material_class": str(extra.get("material_class") or getattr(cfg, "material_class", "") or ""),
        "occ_smearing_family": _policy_scalar(
            extra.get("occ_smearing_family", getattr(cfg, "occ_smearing_family", None) if cfg is not None else None)
        ),
        "occ_smearing_width_ry": _policy_scalar(
            extra.get("occ_smearing_width_ry", getattr(cfg, "occ_smearing_width_ry", None) if cfg is not None else None)
        ),
        "occ_broadening_ev": _policy_scalar(occ_b),
        "mu_ry": float(extra["mu_ry"]) if extra.get("mu_ry") is not None else None,
        "occupation_sha256": str(extra.get("occupation_sha256") or ""),
    }
    for k, v in extra.items():
        base[k] = v
    return _canon_json_value(base)


def _extract_window_section(cfg, meta, extra: dict) -> dict:
    def _edge(name, meta_attr):
        if name in extra and extra[name] is not None:
            return int(extra[name])
        if meta is not None and getattr(meta, meta_attr, None) is not None:
            return int(getattr(meta, meta_attr))
        return None

    b4_raw = _edge("b4", "b_id_4_user")
    b4_log = int(b4_raw) if (b4_raw is not None and int(b4_raw) > 0) else None

    def _logical_edge(name, user_attr, padded_attr):
        if name in extra and extra[name] is not None:
            val = int(extra[name])
            return min(val, b4_log) if (b4_log is not None and val > b4_log) else val
        if meta is not None:
            u_val = getattr(meta, user_attr, None)
            if u_val is not None and int(u_val) > 0:
                val = int(u_val)
                return min(val, b4_log) if (b4_log is not None and val > b4_log) else val
            p_val = getattr(meta, padded_attr, None)
            if p_val is not None:
                val = int(p_val)
                return min(val, b4_log) if (b4_log is not None and val > b4_log) else val
        return None

    base = {
        "b0": _edge("b0", "b_id_0"),
        "b1": _edge("b1", "b_id_1"),
        "b2": _edge("b2", "b_id_2"),
        "b3": _edge("b3", "b_id_3"),
        "b4": b4_raw,
        "b4_chi": _logical_edge("b4_chi", "b_id_4_chi_user", "b_id_4_chi"),
        "b4_sigma": _logical_edge("b4_sigma", "b_id_4_sigma_user", "b_id_4_sigma"),
        "n_q_irr": int(extra["n_q_irr"]) if extra.get("n_q_irr") is not None else None,
        "q_irr_sha256": str(extra.get("q_irr_sha256") or ""),
    }
    for k, v in extra.items():
        if k in ("b4_chi", "b4_sigma") and v is not None:
            continue
        base[k] = v
    return _canon_json_value(base)


def build_artifact_identity(
    *,
    wfn=None,
    cfg=None,
    meta=None,
    sections: tuple[str, ...] = ARTIFACT_IDENTITY_SECTIONS,
    extras: dict | None = None,
    mesh=None,
) -> dict:
    """Build canonical ``{"schema": 1, "sections": {...}, "section_digests": {...}, "digest": ...}``.

    Always computes expected identity from live ``(wfn, cfg, meta, extras)`` — never
    copies provenance from an artifact on disk.
    """
    ex = extras or {}
    built: dict[str, dict] = {}
    for sec in sections:
        if sec not in ARTIFACT_IDENTITY_SECTIONS:
            raise ValueError(
                f"build_artifact_identity: unknown section {sec!r}; "
                f"allowed {ARTIFACT_IDENTITY_SECTIONS}"
            )
        sec_extra = dict(ex.get(sec) or {})
        if sec == "wfn":
            built[sec] = _extract_wfn_section(wfn, cfg, meta, sec_extra)
        elif sec == "basis":
            built[sec] = _extract_basis_section(cfg, meta, sec_extra)
        elif sec == "coulomb":
            built[sec] = _extract_coulomb_section(cfg, meta, sec_extra)
        elif sec == "screening":
            built[sec] = _extract_screening_section(cfg, meta, sec_extra)
        elif sec == "head":
            built[sec] = _extract_head_section(cfg, meta, sec_extra, mesh=mesh)
        elif sec == "occupations":
            built[sec] = _extract_occupations_section(cfg, meta, sec_extra)
        elif sec == "window":
            built[sec] = _extract_window_section(cfg, meta, sec_extra)

    sec_digests = {
        sec: hashlib.sha256(_canonical_json_bytes(built[sec])).hexdigest()
        for sec in built
    }
    overall = hashlib.sha256(_canonical_json_bytes(sec_digests)).hexdigest()
    return {
        "schema": ARTIFACT_IDENTITY_SCHEMA,
        "sections": built,
        "section_digests": sec_digests,
        "digest": overall,
    }


def write_artifact_identity(h5_or_dict, identity: dict) -> None:
    """Write canonical UTF-8 JSON dataset ``artifact_identity_json`` (plus ``coulomb_policy``)."""
    if not isinstance(identity, dict) or identity.get("schema") != ARTIFACT_IDENTITY_SCHEMA:
        raise ValueError(
            f"write_artifact_identity: expected schema={ARTIFACT_IDENTITY_SCHEMA} identity dict"
        )
    payload = _canonical_json_bytes(identity)
    coul = (identity.get("sections") or {}).get("coulomb")
    policy_str = coul.get("policy_str") if isinstance(coul, dict) else None
    if isinstance(h5_or_dict, dict):
        h5_or_dict[ARTIFACT_IDENTITY_DATASET] = payload.decode("utf-8")
        if policy_str:
            h5_or_dict[COULOMB_POLICY_DATASET] = str(policy_str)
        return
    if ARTIFACT_IDENTITY_DATASET in h5_or_dict:
        del h5_or_dict[ARTIFACT_IDENTITY_DATASET]
    h5_or_dict.create_dataset(ARTIFACT_IDENTITY_DATASET, data=np.asarray(payload, dtype="S"))
    if policy_str and COULOMB_POLICY_DATASET not in h5_or_dict:
        h5_or_dict.create_dataset(
            COULOMB_POLICY_DATASET,
            data=np.asarray(str(policy_str).encode("utf-8"), dtype="S"),
        )


def read_artifact_identity(h5_or_dict) -> dict | None:
    """Read ``artifact_identity_json``; returns ``None`` on legacy unstamped artifacts."""
    if h5_or_dict is None:
        return None
    if isinstance(h5_or_dict, (str, Path)):
        with open_h5_settled(str(h5_or_dict), "r") as f:
            return read_artifact_identity(f)
    if isinstance(h5_or_dict, dict):
        if "schema" in h5_or_dict and "sections" in h5_or_dict:
            return h5_or_dict
        raw = h5_or_dict.get(ARTIFACT_IDENTITY_DATASET)
    else:
        if ARTIFACT_IDENTITY_DATASET not in h5_or_dict:
            return None
        raw = h5_or_dict[ARTIFACT_IDENTITY_DATASET][()]
    if raw is None:
        return None
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, (bytes, np.bytes_)):
        text = bytes(raw).decode("utf-8", "replace")
    elif isinstance(raw, np.ndarray):
        text = bytes(raw.tobytes()).decode("utf-8", "replace").rstrip("\x00")
    else:
        text = str(raw)
    text = text.strip()
    if not text:
        return None
    return json.loads(text)


def _identity_values_equal(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-14)
    return a == b


def verify_artifact_identity(
    stored: dict | None,
    expected: dict,
    *,
    required_sections: tuple[str, ...],
    ignore_keys: dict[str, tuple[str, ...]] | None = None,
    allow_legacy: bool = False,
    gate_name: str,
    artifact_path: str,
) -> None:
    """Strict, fail-closed section-by-section provenance gate.

    - If ``stored is None`` and ``not allow_legacy`` -> raises
      ``ValueError("GATE <gate_name>: unstamped legacy artifact ...")``.
    - For each section in ``required_sections``, compares every key of
      ``stored["sections"][sec]`` against ``expected["sections"][sec]``
      (excluding ``ignore_keys.get(sec, ())``) and raises one ``ValueError``
      listing EVERY disagreeing ``section.key``.
    """
    if stored is None:
        if allow_legacy:
            return
        raise ValueError(
            f"GATE {gate_name}: unstamped legacy artifact {artifact_path!s} is missing "
            f"{ARTIFACT_IDENTITY_DATASET!r}; regenerate the artifact or explicitly opt in "
            f"with allow_legacy_unstamped_restart=true."
        )
    if not isinstance(stored, dict) or stored.get("schema") != ARTIFACT_IDENTITY_SCHEMA:
        raise ValueError(
            f"GATE {gate_name}: invalid artifact identity schema in {artifact_path!s}: "
            f"got {stored.get('schema') if isinstance(stored, dict) else type(stored).__name__!r}, "
            f"want {ARTIFACT_IDENTITY_SCHEMA}."
        )
    stored_sections = stored.get("sections") or {}
    expected_sections = (expected or {}).get("sections") or {}
    ign = ignore_keys or {}
    mismatches: list[str] = []

    for sec in required_sections:
        if sec not in expected_sections:
            raise ValueError(
                f"GATE {gate_name}: expected identity missing required section {sec!r}"
            )
        if sec not in stored_sections or not isinstance(stored_sections[sec], dict):
            mismatches.append(f"{sec}: <missing section>")
            continue
        sec_ignore = set(ign.get(sec, ()))
        s_sec = stored_sections[sec]
        e_sec = expected_sections[sec]
        if sec == "coulomb":
            s_pol = s_sec.get("policy") if isinstance(s_sec.get("policy"), dict) else {}
            e_pol = e_sec.get("policy") if isinstance(e_sec.get("policy"), dict) else {}
            pol_keys = list(dict.fromkeys(list(s_pol.keys()) + list(e_pol.keys())))
            for k in pol_keys:
                if k in sec_ignore:
                    continue
                sv = s_pol.get(k, "<absent>")
                ev = e_pol.get(k, "<absent>")
                if k in _LEGACY_EMPTY_COULOMB_KEYS:
                    sv_cmp = "" if sv in ("<absent>", None) else sv
                    ev_cmp = "" if ev in ("<absent>", None) else ev
                    eq = _identity_values_equal(sv_cmp, ev_cmp)
                else:
                    eq = _identity_values_equal(sv, ev)
                if not eq:
                    mismatches.append(f"coulomb.{k}: stored={sv!r} vs running={ev!r}")
            for extra_k in ("v_q_sha256", "v_bispinor_sha256"):
                if extra_k in sec_ignore:
                    continue
                sv = s_sec.get(extra_k, "")
                ev = e_sec.get(extra_k, "")
                # Only enforce tensor content digest when the running expectation supplies one.
                if ev and sv != ev:
                    mismatches.append(f"coulomb.{extra_k}: stored={sv!r} vs running={ev!r}")
            continue

        all_keys = list(dict.fromkeys(list(s_sec.keys()) + list(e_sec.keys())))
        for k in all_keys:
            if k in sec_ignore:
                continue
            sv = s_sec.get(k, "<absent>")
            ev = e_sec.get(k, "<absent>")
            if not _identity_values_equal(sv, ev):
                mismatches.append(f"{sec}.{k}: stored={sv!r} vs running={ev!r}")

    if mismatches:
        raise ValueError(
            f"GATE {gate_name}: provenance mismatch for {artifact_path!s}: "
            + "; ".join(mismatches)
        )




#: The group ``gw.downfold_run`` stamps on a compressed bundle.  Named here,
#: beside the Coulomb-policy stamp, because it is part of the RESTART FORMAT
#: and has two sides: the downfold writes it and the BSE drivers read it.  A
#: reader that needed its own copy of the group name would be a second owner
#: of a format detail, which is the drift this module exists to prevent.
DOWNFOLD_PROVENANCE_GROUP = "downfold_provenance"

#: Restart group of W's dressed long-range channels (``gw.lr_channels``).
LR_CHANNELS_GROUP = "W0_lr"
#: Restart group of bare long-range channel rows ``F = zeta_q(mu, G_a)/sqrt(Omega)``
#: persisted beside ``V_qmunu`` so ``restart = true`` runs can build ``W0_lr``
#: without ``tmp/zeta_q.h5`` (``write_zeta_file = false``).
BARE_LR_CHANNELS_GROUP = "W0_lr_bare"
#: Restart group holding the 2D-slab low-G shell ``zeta_q(mu, G)`` for
#: ``exciton_bands`` / ``kgrid_fine`` without requiring ``zeta_q.h5``.
ZETA_VQ_LR_GROUP = "zeta_vq_lr"
#: Lightweight zeta-fit provenance & geometry metadata persisted in all bundles.
ZETA_FIT_PROVENANCE_DATASET = "zeta_fit_provenance"
ZETA_CUTOFF_RY_DATASET = "zeta_cutoff_ry"
R_MU_FFT_IDX_DATASET = "r_mu_fft_idx"
SYM_MATRICES_DATASET = "sym_matrices"


def _stamp_qirr(f, qirr, n_rmu_logical, *, v_touched, w0_placeholder,
                w0_data, w0_name="W0_qmunu", v_scr_touched=False):
    """Stamp the q_irr tables/attrs onto datasets SlabIO has already written.

    Rank-0 only, called from inside the one h5py block that owns the
    persisted flags.  Never raises past the caller with a half-stamped
    file: :func:`symmetry_maps.stamp_qirr_tensor` writes the table group
    and the version attr together, and the reader's partial-stamp refusal
    is what catches an interrupted write — a file with tables and no
    version is refused rather than read as legacy.
    """
    from ffi import _services
    _services.ensure_on_path()
    from symmetry_maps import stamp_qirr_tensor
    from gw.restart_q_storage import assert_capture_matches

    # THE CROSS-CHECK, BEFORE ANY ATTR IS WRITTEN.  The capture came out of
    # the compute path and the resolution was taken again at the writer; if
    # they describe different centroid sets the file would carry tables that
    # do not reconstruct its own tensor, silently.
    assert_capture_matches(qirr.capture, qirr.resolution,
                           context="restart_bundle")
    tables = qirr.capture.tables()
    verdict = qirr.resolution.verdict
    n_log = int(qirr.capture.n_rmu_logical)
    if n_log != int(n_rmu_logical):
        raise ValueError(
            f"restart_bundle: the captured wedge declares "
            f"n_rmu_logical={n_log} but the writer was told "
            f"{int(n_rmu_logical)}.  The tables would be stripped to one "
            f"extent and the tensor clipped to the other, and the file "
            f"would describe two different centroid sets.")
    if v_touched:
        stamp_qirr_tensor(f, "V_qmunu", tables=tables,
                          closure_verdict=verdict, n_rmu_logical=n_log,
                          data_ready=True)
    if v_scr_touched:
        stamp_qirr_tensor(f, "V_qmunu_scr", tables=tables,
                          closure_verdict=verdict, n_rmu_logical=n_log,
                          data_ready=True)
    if w0_data or w0_placeholder:
        stamp_qirr_tensor(f, w0_name, tables=tables,
                          closure_verdict=verdict, n_rmu_logical=n_log,
                          data_ready=bool(w0_data))
