"""Canonical restart-state I/O for GW/BSE workflows."""
from __future__ import annotations

import os
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from common.collectives import rank0_read, rank0_transaction
from common.log import get_logger
from runtime.padding import (
    authenticate_axis,
    authenticate_padded_axis,
    mesh_divisor,
    padded_axis,
    padded_mu_axis,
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
COULOMB_POLICY_VERSION = 1

#: The keys stamped, in order.  Anything that changes ``v(q+G)`` or where
#: its mini-BZ average lands belongs here; anything that does not, does not.
COULOMB_POLICY_KEYS = (
    "mc_average_vcoul_body",
    "mc_average_placement",
    "mc_average_placement_vcoul",
    "head_minibz_average",
    "bare_coulomb_cutoff",
    "use_bgw_vcoul",
    "bgw_vcoul_file",
    "sys_dim",
)


def coulomb_policy_from_config(cfg, meta=None) -> dict:
    """The Coulomb-kernel policy of a running config, as a flat str dict.

    Reads ``cfg.head`` (and ``meta.sys_dim``) rather than being handed the
    values, so a key added to ``HeadConfig`` and to
    :data:`COULOMB_POLICY_KEYS` is stamped without a third edit at every
    call site.
    """
    head = getattr(cfg, "head", None)
    out = {}
    for k in COULOMB_POLICY_KEYS:
        if k == "sys_dim":
            v = getattr(meta, "sys_dim", None) if meta is not None else None
        else:
            v = getattr(head, k, None)
        out[k] = _policy_scalar(v)
    return out


def _policy_scalar(v) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return repr(float(v))
    return str(v)


def format_coulomb_policy(policy: dict) -> str:
    """``v1;key=value;...`` — one line, sorted by :data:`COULOMB_POLICY_KEYS`.

    Deliberately a readable string rather than JSON or a pickle: the whole
    point of a provenance stamp is that ``h5dump`` answers the question
    without LORRAX in the loop.
    """
    body = ";".join(
        f"{k}={_policy_scalar(policy.get(k))}" for k in COULOMB_POLICY_KEYS)
    return f"v{COULOMB_POLICY_VERSION};{body}"


def parse_coulomb_policy(raw) -> dict | None:
    """Inverse of :func:`format_coulomb_policy`; ``None`` for an unstamped file.

    Tolerates unknown keys (a file written by a newer LORRAX) and missing
    keys (an older one) — both come back in the dict as they are, and the
    comparison below reports them as differences rather than crashing.  A
    stamp is provenance; failing to READ one must never be worse than not
    having it.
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
    return [(k, stamped.get(k, "<absent>"), running.get(k, "<absent>"))
            for k in keys if stamped.get(k, "<absent>") != running.get(k, "<absent>")]




#: The group ``gw.downfold_run`` stamps on a compressed bundle.  Named here,
#: beside the Coulomb-policy stamp, because it is part of the RESTART FORMAT
#: and has two sides: the downfold writes it and the BSE drivers read it.  A
#: reader that needed its own copy of the group name would be a second owner
#: of a format detail, which is the drift this module exists to prevent.
DOWNFOLD_PROVENANCE_GROUP = "downfold_provenance"








def write_restart_state_to_h5(
    filename,
    *,
    n_rmu_logical: int,
    V_qmunu=None,
    psi_parent_y=None,
    psi_parent_y_mun=None,
    psi_parent_y_transverse=None,
    psi_parent_y_transverse_mun=None,
    parent_k_rows=None,
    psi_layout="face",
    n_rmu_transverse_logical: int | None = None,
    enk_full=None,
    S_qmunu=None,
    V0_noG0_munu=None,
    G0_mu_nu=None,
    W0_qmunu=None,
    init_W0: bool = False,
    mesh=None,
    mode: str = "w",
    kgrid: tuple[int, int, int] | None = None,
    band_slices=None,
    qirr=None,
    coulomb_policy=None,
    qp_state_source_record: dict | None = None,
    charge_zeta_identity: dict | None = None,
    zeta_fit_windows=None,
    bispinor_v_receipt: str | None = None,
):
    """Compatibility shim forwarding to :func:`file_io.restart_bundle.write_restart_bundle_v3`.

    Legacy ``psi_parent_y_mun`` and ``psi_parent_y_transverse_mun`` arguments are
    accepted and ignored because schema v3 derives the ``*_mun`` views on-device.
    """
    del psi_parent_y_mun, psi_parent_y_transverse_mun
    from .restart_bundle import write_restart_bundle_v3
    write_restart_bundle_v3(
        filename,
        n_rmu_logical=n_rmu_logical,
        V_qmunu=V_qmunu,
        psi_parent_y=psi_parent_y,
        psi_parent_y_transverse=psi_parent_y_transverse,
        parent_k_rows=parent_k_rows,
        psi_layout=psi_layout,
        n_rmu_transverse_logical=n_rmu_transverse_logical,
        enk_full=enk_full,
        S_qmunu=S_qmunu,
        V0_noG0_munu=V0_noG0_munu,
        G0_mu_nu=G0_mu_nu,
        W0_qmunu=W0_qmunu,
        init_W0=init_W0,
        mesh=mesh,
        mode=mode,
        kgrid=kgrid,
        band_slices=band_slices,
        qirr=qirr,
        coulomb_policy=coulomb_policy,
        qp_state_source_record=qp_state_source_record,
        charge_zeta_identity=charge_zeta_identity,
        zeta_fit_windows=zeta_fit_windows,
        bispinor_v_receipt=bispinor_v_receipt,
    )


def _stamp_qirr(f, qirr, n_rmu_logical, *, v_touched, w0_placeholder,
                w0_data, w0_name="W0_qmunu"):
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
                           context="write_restart_state_to_h5")
    tables = qirr.capture.tables()
    verdict = qirr.resolution.verdict
    n_log = int(qirr.capture.n_rmu_logical)
    if n_log != int(n_rmu_logical):
        raise ValueError(
            f"write_restart_state_to_h5: the captured wedge declares "
            f"n_rmu_logical={n_log} but the writer was told "
            f"{int(n_rmu_logical)}.  The tables would be stripped to one "
            f"extent and the tensor clipped to the other, and the file "
            f"would describe two different centroid sets.")
    if v_touched:
        stamp_qirr_tensor(f, "V_qmunu", tables=tables,
                          closure_verdict=verdict, n_rmu_logical=n_log,
                          data_ready=True)
    if w0_data or w0_placeholder:
        stamp_qirr_tensor(f, w0_name, tables=tables,
                          closure_verdict=verdict, n_rmu_logical=n_log,
                          data_ready=bool(w0_data))


def write_w0_qmunu_to_h5(
    filename, W0_qmunu, *, n_rmu_logical: int, mesh=None, qirr=None,
    name: str = "W0_qmunu",
):
    """Overwrite or append the W0_qmunu dataset in an existing restart file.

    ``n_rmu_logical`` clips the trailing (μ, μ) axes to the logical
    on-disk extent — same contract as ``write_restart_state_to_h5``.

    ``qirr`` IS THE SAME OBJECT V RESOLVED WITH, carrying W's OWN capture.
    This writer re-creates the dataset the placeholder allocated, so it is
    the second half of the coupling: a W0 written on the full BZ into a file
    whose V is a wedge (or the reverse) would be a file no reader can make
    sense of, and the two are kept together by passing one decision to both
    rather than by hoping.  ``None`` is today's behaviour exactly.

    On the wedge arm the capture's parents ARE the data, so ``W0_qmunu`` is
    ``None`` there: the producer never forms the full-q W0 (TASTE 97).

    ``name`` is the dataset written: ``W0_qmunu`` (the default) or a second
    static W of the same layout and q storage, e.g. the ladder W(0)
    (``file_io.restart_bundle.LADDER_W0``), with its own unfold tables.
    """
    from .slab_io import SlabIO

    if W0_qmunu is None and not (qirr is not None and qirr.store_wedge):
        raise ValueError(
            "write_w0_qmunu_to_h5: no W0 array and no q-parent capture; a "
            "full-zone file needs the full-zone W0")
    if qirr is not None and qirr.store_wedge:
        if qirr.capture is None:
            raise ValueError(
                "write_w0_qmunu_to_h5: restart_q_storage resolved to 'ibz' "
                "but no pre-unfold W capture reached the writer.  W's wedge "
                "is the array the Dyson solve produced, one statement before "
                "screening unfolds it; slicing the unfolded W instead would "
                "make the stored block depend on an op-selection policy "
                "nobody froze for this purpose.")
        # PRE-FLIGHT BEFORE MUTATION.  ``_stamp_qirr`` repeats these checks at
        # the metadata seam, but waiting until then would recreate/overwrite
        # W0 first and only afterwards discover that its tables describe a
        # different centroid set or logical extent.
        from gw.restart_q_storage import assert_capture_matches
        assert_capture_matches(
            qirr.capture, qirr.resolution,
            context="write_w0_qmunu_to_h5 preflight")
        capture_n_rmu = int(qirr.capture.n_rmu_logical)
        if capture_n_rmu != int(n_rmu_logical):
            raise ValueError(
                "write_w0_qmunu_to_h5 preflight: captured wedge declares "
                f"n_rmu_logical={capture_n_rmu}, writer was told "
                f"{int(n_rmu_logical)}; refusing before W0 mutation.")
        W0_qmunu = qirr.capture.X_ibz

    # Preflight before SlabIO opens the existing file: a short producer must
    # not recreate/mutate W0 and only then report its bad geometry.
    shape = _mu_logical_shape(
        W0_qmunu.shape, (-2, -1), n_rmu_logical,
        where=f"write_w0_qmunu_to_h5 dataset {name!r}")
    mu_tag = padded_mu_axis(
        int(n_rmu_logical),
        mesh if mesh is not None else int(jax.device_count()))
    authenticate_axis(
        W0_qmunu, mu_tag, axis=-2,
        where=f"write_w0_qmunu_to_h5 dataset {name!r}")
    authenticate_axis(
        W0_qmunu, mu_tag, axis=-1,
        where=f"write_w0_qmunu_to_h5 dataset {name!r}")
    ndim = int(W0_qmunu.ndim)
    shape_attrs = _shape_receipt_attrs(
        W0_qmunu.shape, shape,
        axis_receipts=((ndim - 2, mu_tag), (ndim - 1, mu_tag)))
    with SlabIO(filename, mode="a", mesh=mesh,
) as io:
        _t0 = time.time()
        io.create_dataset(name, shape=shape, dtype=W0_qmunu.dtype,
                          attrs=shape_attrs)
        io.write_slab(name, W0_qmunu)
        # Same instrument as ``write_restart_state_to_h5`` (AF.4c).  This
        # is the SECOND (nq, mu, mu) tensor the run writes -- another
        # 13.34 GB at c2406 -- and it had no telemetry at all, so a repeat
        # of the writer pathology would have been invisible here even
        # after AF instrumented its sibling.
        _log_restart_write(name, shape, W0_qmunu.dtype,
                           time.time() - _t0)

    # W0_ready flag is a per-dataset attr read by bse_io.py.  The q_irr
    # stamp rides in the same rank-0 block, for the same reason as in
    # ``write_restart_state_to_h5``: SlabIO has released the file and no
    # other writer may open it between these two statements.
    def _publish_w0():
        with open_h5_settled(filename, "a") as f:
            set_commit_state(f, False)
            if qirr is not None and qirr.store_wedge:
                _stamp_qirr(f, qirr, n_rmu_logical, v_touched=False,
                            w0_placeholder=False, w0_data=True, w0_name=name)
            f[name].attrs["W0_ready"] = True
            set_commit_state(f, True)
    rank0_transaction(filename, stage="restart.W0_readiness", write=_publish_w0)



#: Restart group of W's dressed long-range channels (``gw.lr_channels``).
LR_CHANNELS_GROUP = "W0_lr"
#: Restart group of bare long-range channel rows ``F = zeta_q(mu, G_a)/sqrt(Omega)``
#: persisted beside ``V_qmunu`` so ``restart = true`` runs can build ``W0_lr``
#: without ``tmp/zeta_q.h5`` (``write_zeta_file = false``).
BARE_LR_CHANNELS_GROUP = "W0_lr_bare"


def write_lr_channels_to_h5(filename, *, Ft, P, gvec, v, q_frac, n_z, sys_dim,
                            head_kernel, n_rmu_logical, mesh):
    """Persist W0's dressed long-range channels beside ``W0_qmunu``.

    Group ``W0_lr``, one row per solve q (the W0 wedge, ``q_frac`` its
    ``q_irr_frac``): ``Ft`` (n_q, n_L, n_rmu) complex, canonical centroid
    order, F̃ = F(1 − χV_b)⁻¹ with F_aμ = ζ_q(μ,G_a)/√Ω; ``P`` (n_q, n_L, n_L)
    = F̃ χ Fᴴ; ``gvec`` (n_q, n_L, 3) the channel G in that q's frame; ``v``
    (n_q, n_L) v(q+G_a) in Ry·bohr³, the value V carries (``head_kernel``:
    ``point`` or ``minibz_average``).  W0 = J + F̃ᴴ[diag(1/v) − P]⁻¹F̃.
    Ft remains a distributed canonical centroid carrier and is written by
    SlabIO to its physical mu extent; only channel metadata is rank-0 serial.
    """
    import jax
    from jax.sharding import NamedSharding, PartitionSpec as PS
    expected = NamedSharding(mesh, PS(None, None, ('x', 'y')))
    if (not isinstance(Ft, jax.Array) or Ft.ndim != 3
            or Ft.dtype != np.dtype(np.complex128)
            or not Ft.sharding.is_equivalent_to(expected, 3)):
        raise ValueError("LR form factors require complex128 all-rank centroid shards")
    if not 0 < int(n_rmu_logical) <= int(Ft.shape[-1]):
        raise ValueError('LR physical centroid count exceeds its device carrier')
    arrays = dict(P=np.asarray(P, np.complex128),
                  gvec=np.asarray(gvec, np.int32), v=np.asarray(v, np.float64),
                  q_frac=np.asarray(q_frac, np.float64))
    nq, nl = map(int, Ft.shape[:2])
    shapes = dict(P=(nq, nl, nl), gvec=(nq, nl, 3), v=(nq, nl), q_frac=(nq, 3))
    if any(arrays[key].shape != shape for key, shape in shapes.items()):
        raise ValueError('LR channel metadata disagrees with its form-factor rows')

    from .slab_io import SlabIO
    name = f"{LR_CHANNELS_GROUP}/Ft"
    # SlabIO owns invalidation, data close and the final commit publication.
    # All small metadata joins its deferred reopen; no other HDF5 writer
    # touches this path before or while the collective handle is live.
    with SlabIO(filename, mode='a', mesh=mesh) as io:
        io.create_dataset(name, shape=tuple(Ft.shape[:-1])+(int(n_rmu_logical),),
                          dtype=Ft.dtype)
        io.write_slab(name, Ft)
        for key, value in arrays.items():
            io.write_attr(f"{LR_CHANNELS_GROUP}/{key}", value)
        io.stamp_dataset_attrs(LR_CHANNELS_GROUP, {
            'n_z': int(n_z), 'sys_dim': int(sys_dim),
            'head_kernel': str(head_kernel),
            'convention': "F_a(mu) = zeta_q(mu, G_a)/sqrt(Omega); W0 = J + Ft^H "
                          "[diag(1/v) - P]^-1 Ft (gw.lr_channels)"})


def write_head_wings_to_h5(
    filename: str,
    *,
    S_direct,
    L,
    R,
    n_mu_logical: int,
):
    """Persist the static (ω = 0) direct head tensor and its two ISDF wings.

    The q → 0 data of the GW head fold (``gw.head_correction.
    fold_small_head_wings_sharded``), so that a restart consumer can rebuild
    the long-wavelength block of ε⁻¹ — wings, local-field head, and in 3D the
    O(1) head-wing term of the body — from the stored body W alone
    (``docs/theory/bgw_epsmat_export.md`` §5, E9–E14).

    - ``S_cart_head_direct`` ``(3, 3)`` complex: the DIRECT (no local fields)
      Cartesian q²-coefficient, ``χ₀₀(q) = Ω qᵀ S q`` in the μ-space
      normalisation below; ``S_cart_head`` is its fold
      ``S + L W(Γ) R / Ω`` when the head is ``head_schur``.
    - ``head_wing_L`` ``(3, N_μ)`` complex: the left wing, the q-linear
      G = 0 row of the ISDF polarizability,
      ``χ₀(0, G) = −Σ_μ (q·L)_μ conj(ζ̃_μ(G))`` with ``q`` Cartesian (1/bohr),
      ``ζ̃_μ`` the restart's Γ interpolation vectors and ``V = Zᴴ diag(v/Ω) Z``
      (Ry); ``L_aμ = Σ_{k,c,v} conj(v^a_{cv,k}) g_{cv,k} ψ*_c(r_μ) ψ_v(r_μ)``,
      ``g = 4 / (N_k n_spin n_spinor ΔE²)`` (``qsgw_head._head_wing_kernel``).
    - ``head_wing_R`` ``(N_μ, 3)`` complex: the right wing,
      ``χ₀(G, 0) = −Σ_μ ζ̃_μ(G) (R q)_μ``; ``R = Lᴴ`` for a static gapped
      response.

    Charge channel only: the wings carry the spin/spinor sum of the density
    response (one channel per restart).  μ in the restart's canonical
    centroid order and logical extent ``n_mu_logical``.  Rank-0-only write
    (3 × N_μ each; no MPI-IO needed).
    """
    S_direct = np.asarray(S_direct, dtype=np.complex128).reshape(3, 3)
    L = np.asarray(L, dtype=np.complex128)[:, : int(n_mu_logical)]
    R = np.asarray(R, dtype=np.complex128)[: int(n_mu_logical), :]
    if L.shape != (3, int(n_mu_logical)) or R.shape != (int(n_mu_logical), 3):
        raise ValueError(
            f"GATE restart_head_wings_shape: got L {L.shape}, R {R.shape}; want "
            f"(3, {int(n_mu_logical)}) and ({int(n_mu_logical)}, 3); why: the wings "
            f"index the restart's logical centroids; fix: pass the ω = 0 wings")

    def _write():
        with open_h5_settled(filename, "a") as f:
            set_commit_state(f, False)
            for name, data in (("S_cart_head_direct", S_direct),
                               ("head_wing_L", L), ("head_wing_R", R)):
                if name in f:
                    del f[name]
                ds = f.create_dataset(name, data=data)
                ds.attrs["omega_ry"] = 0.0
            f["S_cart_head_direct"].attrs["convention"] = "cartesian_q2_coefficient_direct"
            f["head_wing_L"].attrs["convention"] = (
                "chi0(0,G) = -sum_mu (q.L)_mu conj(zeta_mu(G)); q Cartesian 1/bohr; "
                "V = Z^H diag(v/Omega) Z in Ry; S_cart_head = S_direct + L W(Gamma) R / Omega")
            f["head_wing_R"].attrs["convention"] = "chi0(G,0) = -sum_mu zeta_mu(G) (R q)_mu"
            set_commit_state(f, True)
    rank0_transaction(filename, stage="restart.head_wings", write=_write)


def write_head_scalars_to_h5(
    filename: str,
    *,
    vhead: complex | None = None,
    whead: np.ndarray | jnp.ndarray | None = None,
    omega_grid: np.ndarray | jnp.ndarray | None = None,
    S_cart: np.ndarray | jnp.ndarray | None = None,
    head_correction: str | None = None,
    response_kind: str | None = None,
    head_source: str | None = None,
):
    """Persist q=0 Coulomb head scalars to the restart file.

    Stored alongside ``G0_mu_nu``; consumed by ``bse_io._load_ring_subset``
    (and any future Σ-builder) via ``head_correction.apply_q0_head_rank1``.

    - ``vhead``: scalar v(q→0, G=G'=0) in Ry, BGW convention.
    - ``whead``: shape ``(n_omega,)``. Length 1 for static COHSEX,
      length 2 for GN-PPM (static, iω_p).
    - ``omega_grid``: optional ``(n_omega,)`` array of the ω values
      (in Ry) corresponding to ``whead`` — written as an attribute on
      the ``whead`` dataset for consumer interpretation.
    - ``S_cart``: optional ``(3, 3)`` complex — the Cartesian q²-coefficient
      tensor that PRODUCED ``whead[0]``, in the canonical convention of
      ``docs/theory/s-tensor-convention.md``.  ``None`` on the ``epshead``
      head branch, which fits an isotropic γ and has no tensor.
    - ``head_correction``, ``response_kind``, and ``head_source``: optional
      provenance attrs on ``whead``.  Together they distinguish a direct
      epsilon head from a once-folded or already micro-reducible W head, so a
      restart consumer cannot safely infer reduction state from array shape.

      WHY A TENSOR JOINS TWO SCALARS HERE.  ``whead`` is the cell average
      ``⟨v/(1 − v qᵀSq)⟩`` over ONE mini-BZ, so it is bound to the grid it was
      computed on.  Any consumer that changes the grid — and the BSE's
      coarse→fine W densifier does exactly that — needs the INTEGRAND, not the
      average, and rebuilding it means re-reading ``dipole.h5`` and redoing
      the ``S(ω)`` sum.  Nine numbers on a multi-GB restart make that
      unnecessary and, more importantly, make the re-attached head provably
      the same screening the run solved with rather than a re-derivation that
      merely ought to agree.  Absent on restarts written before this existed;
      ``head_correction.resolve_head_S_cart`` falls back to the rebuild.

    Rank-0-only write (these are tiny; no MPI-IO needed).
    """
    # JAX metadata conversion is replicated, before the serial writer.
    if vhead is not None:
        vhead = np.complex128(vhead)
    if whead is not None:
        whead = np.asarray(whead, dtype=np.complex128).reshape(-1)
    if omega_grid is not None:
        omega_grid = np.asarray(omega_grid, dtype=np.float64).reshape(-1)
    if S_cart is not None:
        S_cart = np.asarray(S_cart, dtype=np.complex128).reshape(3, 3)

    def _write_heads():
        with open_h5_settled(filename, "a") as f:
            set_commit_state(f, False)
            if vhead is not None:
                if "vhead" in f:
                    del f["vhead"]
                f.create_dataset("vhead", data=np.complex128(vhead))
            if whead is not None:
                if "whead" in f:
                    del f["whead"]
                arr = np.asarray(whead, dtype=np.complex128).reshape(-1)
                ds = f.create_dataset("whead", data=arr)
                if omega_grid is not None:
                    ds.attrs["omega_grid"] = np.asarray(omega_grid, dtype=np.float64).reshape(-1)
                if head_correction is not None:
                    ds.attrs["head_correction"] = str(head_correction)
                if response_kind is not None:
                    ds.attrs["response_kind"] = str(response_kind)
                if head_source is not None:
                    ds.attrs["head_source"] = str(head_source)
            if S_cart is not None:
                if "S_cart_head" in f:
                    del f["S_cart_head"]
                S = np.asarray(S_cart, dtype=np.complex128).reshape(3, 3)
                sd = f.create_dataset("S_cart_head", data=S)
                sd.attrs["convention"] = "cartesian_q2_coefficient"
                sd.attrs["omega_ry"] = 0.0
            set_commit_state(f, True)
    rank0_transaction(filename, stage="restart.head_scalars", write=_write_heads)




















def write_parent_wavefunctions(filename, psi, *, n_rmu_logical, mesh):
    """Persist an unreduced parent set in canonical centroid order (schema v3)."""
    from .restart_bundle import write_restart_bundle_v3
    write_restart_bundle_v3(
        filename,
        n_rmu_logical=n_rmu_logical,
        psi_parent_y=psi,
        parent_k_rows=np.arange(psi.shape[0]),
        psi_layout="axis",
        mesh=mesh,
        mode="a",
    )
