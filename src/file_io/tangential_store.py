"""Canonical tangential model and construction scratch I/O.

The physical convention is Wc(z) = b (z_Ry**2 - Lambda)**-1 b†.
The on-disk dataset remains ``factor`` for compatibility; it stores b.
b is never divided by sqrt(2 Omega) here. Bulk payloads cross SlabIO only;
centroid packing belongs exclusively to these I/O boundaries. All entry points
are collective over the supplied mesh, including validation and publication.
"""
from __future__ import annotations
import lxkit

import hashlib
from functools import lru_cache, partial
from contextlib import contextmanager
import json
import os
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P

from runtime.padding import combined_divisor, padded_axis, spec_divisor
from common import timing
from common.log import get_logger, record as log_record
from runtime.renames import disk_name
from common.collectives import (_host_pool_map,
                                device_put_process_local,
                                device_put_process_local_cached,
                                device_put_process_tiles,
                                process_rank, psum_replicate,
                                rank0_read, rank0_transaction)
from file_io._collective_io_guard import CollectiveIOGuard
from file_io.slab_io import SlabIO, iter_device_shard_strips, mesh_divisible_shape
from file_io.commit_state import (agree_io_refusal, assert_committed, open_h5_settled,
                                  rank0_read_payload, set_commit_state)
from symmetry_maps import QirrTables, validate_qirr_tables

log = get_logger(__name__)

SCHEMA = "lorrax.tangential.v1"
BANK_SCHEMA = "lorrax.tangential-bank.v3"
SECTOR_SCHEMA = "lorrax.tangential-sectors.v1"
_TABLE_KEYS = ("irr_idx_q", "sym_idx_q", "q_irr_frac", "sym_perm", "L_table")
_IDENTITY_KEYS = ("iteration_id", "hamiltonian", "energies", "occupations",
                  "wavefunctions", "centroids")


def _refuse(message):
    raise ValueError(f"GATE tangential_store: {message}; want: authenticated "
                     "current-map canonical scalar model; fix: rebuild the artifact")


def atomic_write_text(path: Path, text: str) -> None:
    """Publish UTF-8 text atomically via a sibling temp file, fsync, and ``os.replace``."""
    import secrets
    import socket

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(
        f".{target.name}.{socket.gethostname()}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
    )
    fd = None
    created = False
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
        created = True
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fd = None
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
    except BaseException:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        if created:
            try:
                os.unlink(tmp)
            except OSError:
                pass
        raise


def charge_representation(meta):
    """True when the bank operator is the spin-traced charge response.

    The response stream traces both spinor endpoints into one ``[q, mu, mu]``
    charge operator. A four-component kinetic-balance carrier retains the
    two-component source WFN identity; it does not add current vertices here.
    """
    nspinor = int(meta.nspinor)
    source_spinor = int(getattr(meta, "nspinor_wfnfile", nspinor))
    return (nspinor == 1 or (nspinor == 2 and source_spinor == 2)
            or (nspinor == 4 and source_spinor == 2))


def _capacity(meta):
    """Require the map ledger; unknown caller lifetimes never mean zero."""
    ledger = getattr(meta, "tangential_capacity", None)
    if ledger is None:
        _refuse("missing map CapacityLedger before tensor I/O")
    ledger.live_stages
    expected = dict(nq=int(meta.nk_tot),nspinor=int(meta.nspinor),
                    nmu=int(meta.mu_basis.n_logical),
                    px=int(meta.mu_basis.mesh_xy.shape["x"]),
                    py=int(meta.mu_basis.mesh_xy.shape["y"]))
    if ledger.geometry != expected:
        _refuse("capacity ledger geometry differs from current map")
    return ledger


def _check_io_capacity(ledger, mesh, header):
    if ledger is None:
        _refuse("tensor reader requires capacity")
    expected = dict(nq=len(header["qirr"]["irr_idx_q"]),
                    nspinor=header["nspinor"],nmu=header["n_mu_logical"],
                    px=int(mesh.shape["x"]),py=int(mesh.shape["y"]))
    if "capacity_geometry" in header:
        expected = dict(header["capacity_geometry"], px=int(mesh.shape["x"]),
                        py=int(mesh.shape["y"]))
    if ledger.geometry != expected:
        _refuse("capacity ledger geometry differs from stored model/current mesh")
    ledger.live_stages


def _local_bytes(shape, dtype, mesh, spec):
    """Maximum local payload bytes for an already divisible named layout."""
    count = int(np.prod(shape))
    for axes in spec:
        if axes is not None:
            for axis in ((axes,) if isinstance(axes, str) else axes):
                count //= int(mesh.shape[axis])
    return count * np.dtype(dtype).itemsize


#: Bytes per converted axis for a conversion's index tables and scalars (at most
#: 352 B measured on CPU, P4 and P16).
_INDEX_SLACK = 4096


def _conversion_bytes(basis, shape, spec, *, unpack, operator=False, axis=1):
    """Argument, output and temporary bytes per rank of one centroid conversion, from shapes.

    Each converted axis pads the rank's tile to the common carrier (and its
    exchange axis to the shard count), exchanges it twice around a local gather
    and crops, so two padded tiles are live at once. The operator form converts
    a bounded q tile at a time, both axes in turn, and also holds the first
    axis's result. Index tables and scalars add at most a few hundred bytes
    (``_INDEX_SLACK``). Shapes alone decide the figure, so every rank prices the
    same bytes. Inputs supplied by a writer belong to its caller's live
    reservation; a reader owns its canonical input too.
    """
    mesh = basis.mesh_xy
    argument = _local_bytes(shape, np.complex128, mesh, spec)
    if basis.is_identity:
        return argument, argument, 0
    ndim = len(shape)
    axes = (ndim - 2, ndim - 1) if operator else (int(axis) % ndim,)
    common = max(basis.n_canonical, basis.n_packed)
    target = basis.n_canonical if unpack else basis.n_packed
    shards = [int(spec_divisor(mesh, spec, i)) for i in range(ndim)]
    local = [int(n) // d for n, d in zip(shape, shards)]
    if operator:
        local[0] = min(local[0], max(1, (256 << 20) // (16 * int(np.prod(local[1:])))))
    tile, out, held = list(local), list(local), 0
    for n, i in enumerate(axes):
        split = max((j for j in range(ndim) if j != i), key=lambda j: local[j])
        tile[i] = common // shards[i]
        tile[split] = -(-tile[split] // shards[i]) * shards[i]
        out[i] = target // shards[i]
        if n < len(axes) - 1:
            held = int(np.prod(out))
    temporary = 16 * (2 * int(np.prod(tile)) + held) + _INDEX_SLACK * len(axes)
    output = _local_bytes([target if i in axes else n for i, n in enumerate(shape)],
                          np.complex128, mesh, spec)
    return argument, output, temporary


def _admit(ledger, stage, resident, workspace=0, *, host_payload=0,
           device_panel=0, host_metadata=0, native_host=False, io=None):
    """Reserve device bytes and emit a separate host-staging receipt.

    Caller live_stages must cover ALL supplied device arguments and other
    arrays retained across this call; store reservations own only additional
    buffers. Host payload copies never exceed the local device panel.
    Native phdf5 staging rounds each read/write high-water buffer to 2 MiB.
    """
    if ledger is None:
        _refuse("payload authentication requires the map capacity ledger")
    high_water = int(device_panel)
    if io is not None:
        high_water = max(high_water,getattr(io,"_tangential_host_high_water",0))
        io._tangential_host_high_water = high_water
    host = dict(status="PASS" if host_payload <= device_panel else "FAIL",
                payload_copy_bytes_per_rank=int(host_payload),
                device_panel_bytes_per_rank=int(device_panel),
                metadata_bytes_per_rank=int(host_metadata),
                native_staging_bytes_per_rank=(2*((high_water+2097151)//2097152)*2097152
                                               if native_host and high_water else 0),
                scope="host bytes; excluded from device 3U admission")
    if host["status"] != "PASS":
        _refuse("host payload copy exceeds its bounded device panel")
    row = ledger.reserve(f"store.{stage}.{len(ledger.entries)}",
                         resident_bytes_per_rank=int(resident),
                         workspace_bytes_per_rank=int(workspace),
                         concurrent_with=ledger.live_stages, book=False)
    # Booked as an increment: beside the bytes in use at the stage's entry (measured), which
    # hold the caller's arrays whether or not a live row names them.
    from dataclasses import replace
    from lxkit import memory
    # One part per kind: kinds admitted together (a multi-field read or write) sum; a kind admitted
    # again in turn keeps its largest (run30k spole.bank: 5 x 2 bank writes of 4.5 GB, freed in
    # turn; a part per admission summed them, 36 GB over).
    memory.book(replace(ledger.price(row), operands=memory.Term(), increment=True, label=f"store.{stage}"))
    if jax.process_index() == 0:
        _receipt = _json(dict(device=row, host=host))
        log.debug("[tangential_store capacity] " + _receipt,
                  extra=log_record("file_io.tangential_store_capacity", json=_receipt))
    return row


def _json(value):
    def encode(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, np.generic):
            return x.item()
        if isinstance(x, complex):
            return {"real": x.real, "imag": x.imag}
        if isinstance(x, ResidentSectorModel):
            return str(x)
        raise TypeError(f"not JSON metadata: {type(x).__name__}")
    return json.dumps(value, default=encode, sort_keys=True, separators=(",", ":"),
                      allow_nan=False)


def _span(span, n, name):
    if isinstance(span, slice):
        if span.step not in (None, 1):
            _refuse(f"{name} must be contiguous, got {span}")
        lo, hi = 0 if span.start is None else span.start, n if span.stop is None else span.stop
    else:
        if len(span) != 2:
            _refuse(f"{name} needs (start, stop), got {span}")
        lo, hi = span
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer))
           for v in (lo, hi)) or not 0 <= lo < hi <= n:
        _refuse(f"{name} out of bounds: {span}, extent {n}")
    return int(lo), int(hi)


def _check_identity(actual, expected):
    for name in _IDENTITY_KEYS:
        if not isinstance(actual.get(name), str) or not actual[name]:
            _refuse(f"identity missing nonempty {name}")
    if _json(actual) != _json(expected):
        mismatches = [f"{key}: got {actual.get(key)!r}, want {expected.get(key)!r}"
                      for key in sorted(set(actual) | set(expected))
                      if key not in actual or key not in expected
                      or _json(actual[key]) != _json(expected[key])]
        _refuse("stale input/SC identity; " + "; ".join(mismatches))


def _read_header_from_handle(f, path):
    assert_committed(f, path=path)
    if "header_json" not in f:
        _refuse("missing header_json")
    raw = f["header_json"][()]
    return json.loads(raw.decode() if isinstance(raw, bytes) else str(raw))


def _read_header(path):
    if isinstance(path, (ResidentBankPayload, ResidentSectorModel)):
        if path.header_json is None:
            _refuse(f"{path} has no committed header")
        return json.loads(path.header_json)
    with open_h5_settled(path, "r") as f:
        return _read_header_from_handle(f, path)



def _read_header_once(path, *, stage):
    """``_read_header`` for every rank, read by rank 0 alone (``rank0_read``)."""
    if isinstance(path, (ResidentBankPayload, ResidentSectorModel)):
        return _read_header(path)
    return rank0_read(path, stage=stage, read=lambda: _read_header(path))

def _write_header(io, header):
    io.write_attr("header_json", np.bytes_(_json(header)))


def _read_staging_header(path):
    """Close every serial reader before any rank can reopen the staged writer."""
    header = error = None
    try:
        if isinstance(path, ResidentSectorModel):
            if path.header_json is not None:
                header = _read_header(path)
        else:
            header = rank0_read(path, stage="tangential.staging_header/read",
                                read=lambda: _read_header(path) if Path(path).exists() else None)
    except BaseException as exc:
        error = exc
    agree_io_refusal(error, path=path, stage="tangential.staging_header")
    return header


def _stamp_header(path, header, stage):
    # Only metadata, after every collective handle has closed.
    if isinstance(path, ResidentBankPayload):
        path.header_json = _json(header)
        return
    def publish():
        with open_h5_settled(path, "a") as f:
            if "header_json" in f:
                del f["header_json"]
            f.create_dataset("header_json", data=np.bytes_(_json(header)))
            f.flush()
    rank0_transaction(path, stage=stage, write=publish)


def _basis_digest(basis, fft_grid):
    """SHA-256 of the basis's canonical rows (int32 LE); rows off the FFT box
    append their int64 lattice (the centroid digest rule of
    ``file_io.wfn_basis.centroid_table_md5``)."""
    data = np.asarray(basis.canonical_indices, dtype="<i4").tobytes()
    if tuple(basis.lattice) != tuple(int(v) for v in fft_grid):
        data += np.asarray(basis.lattice, dtype="<i8").tobytes()
    return hashlib.sha256(data).hexdigest()


def _check_basis(meta, header, basis=None):
    """Authenticate scientific centroid order independently of mesh padding."""
    basis = meta.mu_basis if basis is None else basis
    digest = _basis_digest(basis, meta.fft_grid)
    logical = (header["photon_layout"]["logical_extents"][0]
               if "photon_layout" in header else header["n_mu_logical"])
    if "photon_layout" in header:
        side = header["photon_layout"]["mesh_side"]
        if any(int(basis.mesh_xy.shape[a]) != side for a in ("x", "y")):
            _refuse("photon scratch mesh differs from its recorded packed ordering")
    if (basis.n_logical != logical
            or int(meta.nspinor) != header["nspinor"]
            or digest != header["centroid_digest"]):
        _refuse("reader/writer logical centroid or spin identity changed")
    return basis


def _metadata(meta, tables, recipe, identity, ordered=None, *, basis=None, sector=None, photon=False):
    """Authenticate small scientific identities; no tensor data is gathered.

    ``tables`` is a plain mapping with canonical ``qirr`` (QirrTables),
    ``q_irr_full_idx`` and the generating ``sym`` (SymMaps). The endpoint
    basis owns logical centroid identity and I/O packing. Sector factors
    use the complete bispinor map's capacity ledger.
    """
    _check_identity(identity, identity)
    basis = meta.mu_basis if basis is None else basis
    if photon:
        if int(meta.nspinor) != 4 or sector is not None or ordered is not None:
            _refuse("photon metadata requires a four-component scratch bank")
    elif sector is None:
        if not charge_representation(meta):
            _refuse(f"unsupported Nspinor={meta.nspinor}")
    elif sector not in ("CC", "TT", "CT_C", "CT_T") or int(meta.nspinor) != 4:
        _refuse("sector factors require Nspinor=4 and CC/TT/CT_C/CT_T")
    sym = tables["sym"]
    # A bank (ordered=None) follows the measured TRS state; a model store
    # states its representation and must agree with it.
    bank = ordered is None
    if bank:
        ordered = photon or not bool(sym.trs_allowed)
    elif (bool(sym.trs_allowed) == bool(ordered)
          and not (ordered and sector in ("CT_C", "CT_T"))):
        _refuse("ordered representation requires authenticated broken TRS" if ordered
                else "TRS-broken representation is unsupported")
    qt = tables["qirr"].logical(basis.n_logical).canonical()
    validate_qirr_tables(qt, qt.n_q_ibz, basis.n_logical)
    qids = np.asarray(tables["q_irr_full_idx"])
    if (qids.dtype.kind not in "iu" or qids.shape != (qt.n_q_ibz,)
            or np.any(qids < 0) or np.any(qids >= qt.n_q_full)
            or len(np.unique(qids)) != len(qids)
            or not np.array_equal(qt.irr_idx_q[qids], np.arange(qt.n_q_ibz))):
        _refuse("q_irr_full_idx does not identify canonical raw parents")
    rows = np.arange(qt.sym_perm.shape[0], dtype=np.int32)
    rotation, translation, antiunitary = sym.operation_rows(rows)
    spin = sym.spinor_action(rows, nspinor=1)
    active = np.asarray(sym.active_symmetry_rows, dtype=np.int32)
    if not np.all(np.isin(qt.sym_idx_q, active)):
        _refuse("QirrTables uses unauthorized operation rows")
    if not isinstance(recipe, dict) or not recipe:
        _refuse("missing resolved recipe and gate versions")
    centroid_hash = _basis_digest(basis, meta.fft_grid)
    if sector is not None:
        recipe = dict(recipe, operator_realization="raw-sector-endpoint-v1")
    header = {
        "schema": SCHEMA, "identity": identity, "recipe": recipe,
        "recipe_hash": hashlib.sha256(_json(recipe).encode()).hexdigest(),
        # Keep the v1 disk spelling for existing models; its C denotes b.
        "normalization": ("Wc_q=sum_q C C_dagger/(2W(z_Ry-W))-sum_(-q) conj(C) C^T/(2W(z_Ry+W)), W=sqrt(Lambda_Ry2)"
                          if ordered and not bank else "Wc=C/(z_Ry^2-Lambda_Ry2)*C_dagger"),
        "units": {"factor": "Ry^(3/2)", "poles2_ry2": "Ry^2"},
        # An ordered bank is not even in s; consumers that need the TRS form
        # (constructor, operator realizer) refuse this representation by name.
        # An ordered model store keeps positive poles per parent.
        "representation": (("charge-ordered-z" if bank else "scalar-ordered-ph")
                           if ordered else "scalar-trs-even-s"),
        "parent_convention": "raw-parent",
        "n_q_irr": qt.n_q_ibz, "n_q_full": qt.n_q_full,
        "n_mu_logical": basis.n_logical, "nspinor": int(meta.nspinor),
        "centroid_digest": centroid_hash,
        "grid": [int(meta.nkx), int(meta.nky), int(meta.nkz)],
        "fft_grid": np.asarray(meta.fft_grid).tolist(),
        "q_order": "canonical-full-flat", "q_shift": [0.0, 0.0, 0.0],
        "q_irr_full_idx": qids.tolist(),
        "qirr": {**{k: getattr(qt, k).tolist() for k in _TABLE_KEYS},
                 "n_sym_spatial": qt.n_sym_spatial, "digest": qt.digest()},
        "operations": {"rows": rows.tolist(), "rotation": rotation.tolist(),
                       "translation": translation.tolist(),
                       "antiunitary": antiunitary.tolist(),
                       "spin_real": np.real(spin).tolist(),
                       "spin_imag": np.imag(spin).tolist(),
                       "authorized_rows": active.tolist(),
                       "typing_source": str(sym.operation_typing_source)},
        "finalized": False,
    }
    if sector is not None:
        header.update(sector=sector, factor_components=3 if sector in ("TT", "CT_T") else 1,
                      capacity_geometry=dict(_capacity(meta).geometry))
        header["representation"] = "sector-ordered-ph" if ordered else "sector-trs-even-s"
    if ordered:
        header["ordered"] = True
    return header


def _metadata_items(header):
    """``(dataset_name, value)`` pairs for typed small tables authenticated by ``header``."""
    items = [("q_irr_full_idx", np.asarray(header["q_irr_full_idx"], np.int64))]
    qt = header["qirr"]
    for name in _TABLE_KEYS:
        dtype = np.float64 if name == "q_irr_frac" else np.int32
        items.append(("qirr/" + name, np.asarray(qt[name], dtype)))
    items.append(("qirr/n_sym_spatial", np.int64(qt["n_sym_spatial"])))
    for name, value in header["operations"].items():
        if name == "typing_source":
            value = np.bytes_(value)
        elif name in ("rows", "rotation", "authorized_rows"):
            value = np.asarray(value, np.int32)
        elif name == "antiunitary":
            value = np.asarray(value, np.int8)
        else:
            value = np.asarray(value, np.float64)
        items.append(("operations/" + name, value))
    return items


def _put_h5_dataset(h5, name, value):
    """Create or replace a small contiguous metadata dataset on an open rank-0 HDF5 handle."""
    if name in h5:
        del h5[name]
    h5.create_dataset(name, data=value)


def _write_metadata_h5(h5, header):
    """Persist typed small tables directly onto an open rank-0 HDF5 handle."""
    for name, value in _metadata_items(header):
        _put_h5_dataset(h5, name, value)


def _write_metadata(io, header):
    """Persist typed small tables, with the JSON header authenticating them."""
    for name, value in _metadata_items(header):
        io.write_attr(name, value)


def _replicated_host(arr) -> np.ndarray:
    """Read a small replicated device array (or host ndarray) to host without collective gather."""
    if isinstance(arr, np.ndarray):
        return arr
    shards = getattr(arr, "addressable_shards", None)
    if shards and getattr(getattr(arr, "sharding", None), "is_fully_replicated", False):
        return np.asarray(shards[0].data)
    return np.asarray(jax.device_get(arr))


def _live_poles_host(poles, counts) -> np.ndarray:
    """Apply the inactive-column sentinel ``1.0`` on host for tiny replicated pole tables."""
    p = np.asarray(_replicated_host(poles), dtype=np.float64)
    k = np.asarray(_replicated_host(counts), dtype=np.int64)
    if p.shape[-1] == 0:
        return np.ones(p.shape, dtype=np.float64)
    active = np.arange(p.shape[-1], dtype=np.int64)[None, :] < k[:, None]
    return np.ascontiguousarray(np.where(active, p, 1.0), dtype=np.float64)


def _read_poles_host(io, *, shape=None, offset=None, valid_shape=None) -> np.ndarray:
    """Read tiny replicated ``poles2_ry2`` directly to host (0 XLA compiles on SlabIO)."""
    if isinstance(io, ResidentSectorModel):
        arr = io.read_slab("poles2_ry2", shape=shape, offset=offset,
                           valid_shape=valid_shape, partition_spec=P())
        return np.asarray(_replicated_host(arr), dtype=np.float64)
    kwargs = {"partition_spec": P(), "as_numpy": True}
    if shape is not None:
        kwargs["shape"] = shape
    if offset is not None:
        kwargs["offset"] = offset
    if valid_shape is not None:
        kwargs["valid_shape"] = valid_shape
    return np.asarray(io.read_slab("poles2_ry2", **kwargs), dtype=np.float64)


def _poles_valid_host(poles2, K):
    """The poles/counts part of factor validation on host arrays (the same predicates)."""
    active = np.arange(poles2.shape[1])[None, :] < K[:, None]
    return bool(np.all(np.isfinite(poles2))
                & np.all(np.where(active, poles2 > 0, poles2 == 1))
                & np.all(np.where(active[:, 1:], poles2[:, 1:] >= poles2[:, :-1], True)))


@jax.jit
def _factor_b_valid(b, K):
    """The factor part of factor validation: finite, exact zero past each count."""
    active = jnp.arange(b.shape[3])[None, :] < K[:, None]
    return jnp.all(jnp.isfinite(b)) & jnp.all(jnp.where(active[:, None, None, :], True, b == 0))


def _placed_counts(b, K):
    """``K`` replicated on ``b``'s mesh, placed once per distinct count vector."""
    from jax.sharding import NamedSharding, PartitionSpec
    sharding = getattr(b, "sharding", None)
    if not isinstance(sharding, NamedSharding):
        return K
    return device_put_process_local_cached(np.ascontiguousarray(K), NamedSharding(sharding.mesh, PartitionSpec()))


@timing.timed("factor_validation")
def _check_factor(b, poles2, K, pending=None, device_counts=None):
    """Gate the physical active prefix and exact inactive sentinel.

    ``pending`` (a list): the device half of the verdict is appended there instead of
    read now, and the caller refuses on all of them in one read (:func:`_refuse_invalid`).
    ``device_counts``: the same counts ``K`` already on the devices (replicated int64, the
    constructor's own), used by the device half so no count crosses from the host; the host
    predicates on ``K`` are unchanged.
    """
    if b.dtype != np.complex128 or poles2.dtype != np.float64 or K.dtype != np.int64:
        _refuse(f"dtypes {(b.dtype, poles2.dtype, K.dtype)}")
    if b.ndim != 4 or poles2.shape != (b.shape[0], b.shape[3]) or K.shape != (b.shape[0],):
        _refuse("factor/poles/count shape mismatch")
    K_h = np.asarray(_replicated_host(K), dtype=np.int64)
    if np.any(K_h < 0) or np.any(K_h > b.shape[3]):
        _refuse("K outside factor column capacity")
    poles_h = np.asarray(_replicated_host(poles2), dtype=np.float64)
    if not _poles_valid_host(poles_h, K_h):
        _refuse_invalid([False])
    ok = _factor_b_valid(b, _placed_counts(b, K_h) if device_counts is None else device_counts)
    if pending is not None:
        pending.append(ok)
        return
    _refuse_invalid([ok])


def _refuse_invalid(oks):
    """Refuse when any verdict in ``oks`` (host bools or replicated device scalars) is false;
    the device ones are read back in one batched transfer (zero extra compiles)."""
    device = [ok for ok in oks if not isinstance(ok, (bool, np.bool_))]
    good = all(bool(ok) for ok in oks if isinstance(ok, (bool, np.bool_)))
    if good and device:
        good = all(bool(v) for v in jax.device_get(device))
    if not good:
        _refuse("nonfinite, unsorted/nonpositive active poles or invalid inactive sentinel")


@timing.timed("tangential_store.write_model")
def write_tangential_model(path, b, poles2, K, *, q_span, meta, tables,
                            recipe, receipts, ordered=False, basis=None, sector=None,
                            device_counts=None):
    """Stage a bounded q batch and finalize automatically at complete K census.

    Parameters
    ----------
    b : jax.Array, complex128, (parent, mu_p, spin, Kp)
        Physical Ry^(3/2) factor; NamedSharding(mesh_xy,P(None,'x',None,'y')).
    poles2 : jax.Array, float64, (b, Kp)
        Sorted squared poles in Ry², same padded column capacity as b.
    K : array, int64, (b,)
        Physical active counts; inactive b=0 and poles2=1 exactly.
    device_counts : jax.Array, int64, (b,), replicated, optional
        The same counts on the devices (the constructor's, read to the host as ``K``). The
        device checks, the final pole rows and a whole-model digest take them, so no count
        crosses from the host; without them ``K`` is placed (once per distinct vector).
    q_span : slice or pair of int
        Contiguous canonical raw-parent range [start, stop).
    meta, tables, recipe, receipts : bundles / dict
        Packed basis, canonical tables, resolved recipe, and construction
        receipts including ``identity`` with current SC/input content identities.
    basis : PackedCentroidBasis, optional
        Scientific endpoint basis; defaults to meta.mu_basis. Current
        endpoints supply the existing transverse basis. Capacity remains
        charged to the complete map's ledger, not a fictitious sector map.
    sector : str, optional
        CC, TT, CT_C or CT_T on Nspinor=4 maps. TT and CT_T have three
        component rows. CT_C and CT_T store the two factors of one CT
        model; the construction owner must bind their common pole census.

    Returns
    -------
    dict
        Header; finalized and digest are published only after all parents close.
        Staging plus final datasets use at most twice the compact payload bytes.
    """
    with timing.section("staging"):
        basis = meta.mu_basis if basis is None else basis
        header = _metadata(meta, tables, recipe, receipts["identity"], ordered,
                           basis=basis, sector=sector)
        components = header.get("factor_components", 1)
        mesh = basis.mesh_xy
        want = NamedSharding(mesh, P(None, "x", None, "y"))
        if not isinstance(b, jax.Array) or not b.sharding.is_equivalent_to(want, 4):
            _refuse("constructor factor is not the declared XY handoff")
        if b.shape[1:3] != (basis.n_packed, components):
            _refuse("factor does not use the current packed centroid basis")
        ledger = _capacity(meta)
        arg, output, temporary = _conversion_bytes(basis, b.shape, want.spec, unpack=True)
        # One factor-sized envelope covers eager finite/sentinel check scratch.
        _admit(ledger, "write_model", output, temporary+arg+3*int(poles2.size)*8,
               device_panel=max(arg,output,8*int(poles2.size)), native_host=True)
        K = np.asarray(K)
        if device_counts is not None and tuple(device_counts.shape) != K.shape:
            _refuse("device counts do not match K")
        _check_factor(b, poles2, K, device_counts=device_counts)
        lo, hi = _span(q_span, header["n_q_irr"], "q_span")
        if hi - lo != b.shape[0]:
            _refuse("q_span does not match factor batch")
        previous = _read_staging_header(path)
        if previous is not None:
            if previous["finalized"]:
                _refuse("finalized models are immutable")
            for key in header:
                if key != "finalized" and _json(previous[key]) != _json(header[key]):
                    _refuse(f"staging identity changed: {key}")
            header = previous
        else:
            header.update(written_q=[False] * header["n_q_irr"],
                          K=[0] * header["n_q_irr"], batches=[], construction_receipts=[])
        if any(header["written_q"][lo:hi]):
            _refuse("q_span already committed; never overwrite staged parents")
        live = int(K.max(initial=0))
        width = _k_extent(meta, header, live, record=False)
        name = f"staging/q{lo}_{hi}"
        # A known final extent (``_direct_extent``) puts the batch straight into
        # the final datasets: no staging group written, synced, read back,
        # copied and deleted (Ni 20^3 P64 bispinor: 267 s per map, 0.2-5 % GPU).
        # The census and the commit land as for a staged batch.
        extent = (previous.get("direct_extent") if previous is not None
                  else _direct_extent(meta, header, live, whole=(lo, hi) == (0, header["n_q_irr"])))
    with timing.section("canonical_basis_conversion_and_packing"):
        canonical = basis.unpack_axis(b, 1)
    if isinstance(path, ResidentSectorModel):
        # The staged batch stays on the devices; its dataset extents are the
        # file's, so finalization trims exactly what the file would store.
        path.staging[name] = (canonical, poles2, width)
        header["written_q"][lo:hi] = [True] * (hi-lo)
        header["K"][lo:hi] = K.tolist()
        header["batches"].append({"lo": lo, "hi": hi, "width": width, "name": name})
        header["construction_receipts"].append({"q_span": [lo, hi], "receipt": receipts})
        path.header_json = _json(header)
        del canonical
        if all(header["written_q"]):
            return _finalize_model(path, meta=meta, header=header, basis=basis)
        return header
    if extent and live > extent:
        # A batch past the held extent: the direct datasets become one staged
        # batch (a rank-0 link move) and this and every later batch stages.
        _INFLIGHT_DIGEST_BATCHES.pop(str(Path(path).resolve()), None)
        _invalidate_finalized_digest(path)
        _stage_direct(path, header)
        extent = None
    if extent:
        is_first = previous is None
        if is_first:
            _INFLIGHT_DIGEST_BATCHES.pop(str(Path(path).resolve()), None)
            _invalidate_finalized_digest(path)
            header["direct_extent"] = extent
            est_cols = max(1, int(extent or 0), int(width or 0), int(live or 0))
            expected_bytes = (
                int(header["n_q_irr"]) * int(header["n_mu_logical"]) * int(components)
                * est_cols * 16
            )
        else:
            expected_bytes = None
        factor_shape = (header["n_q_irr"], header["n_mu_logical"], components, int(extent))
        row_hash_out: list = []
        # Consolidated direct path: allocate/reuse early_alloc contiguous "factor"
        # directly via SlabIO.open_contig_writer (preserving Lustre prestripe on
        # mode="w" with zero PHDF5 open/close or late->early delete/recreate cycle),
        # zero-pad extent > written inline, and compute SHA-256 digests in-flight.
        # At P >= 256 on shared Lustre/GPFS, fall back to collective PHDF5 SlabIO.
        use_posix_contig = SlabIO.direct_posix_contig_write_allowed(path, mesh=mesh)
        if use_posix_contig:
            with SlabIO.open_contig_writer(
                path,
                {"factor": (factor_shape, np.complex128)},
                mesh=mesh,
                mode="w" if is_first else "a",
                expected_bytes=expected_bytes,
                reuse_matching=(not is_first),
                commit_on_close=False,
                require_committed=(not is_first),
            ) as cw:
                with timing.section("write_slab"):
                    written_poles = _write_final_batch(
                        cw, mesh, basis, header, canonical, poles2, K, lo, extent,
                        device_counts=device_counts, row_hash_out=row_hash_out,
                    )
                if row_hash_out:
                    # write_4d_face finished all D2H staging and populated row_hash_out,
                    # so free the unpacked GPU temporary BEFORE cw.__exit__ flush/barrier/fsync.
                    if isinstance(canonical, jax.Array) and canonical is not b and not canonical.is_deleted():
                        canonical.delete()
                    canonical = None
        else:
            with SlabIO(
                path,
                mode="w" if is_first else "a",
                mesh=mesh,
                expected_bytes=expected_bytes,
                commit_on_close=False,
            ) as io:
                io.create_dataset("factor", shape=factor_shape, dtype=np.complex128)
                io.create_dataset(
                    "poles2_ry2",
                    shape=(int(header["n_q_irr"]), int(extent)),
                    dtype=np.float64,
                )
                with timing.section("write_slab"):
                    written_poles = _write_final_batch(
                        io, mesh, basis, header, canonical, poles2, K, lo, extent,
                        device_counts=device_counts,
                    )
        with timing.section("host_digest_hashing"):
            _record_inflight_batch(
                path, extent, lo, hi, canonical, np.asarray(written_poles),
                nmu=header["n_mu_logical"], components=components, mesh=mesh,
                precomputed_row_hash=(row_hash_out[0] if row_hash_out else None),
            )
        header["written_q"][lo:hi] = [True] * (hi - lo)
        header["K"][lo:hi] = K.tolist()
        header["batches"].append({"lo": lo, "hi": hi, "width": extent, "name": None})
        header["construction_receipts"].append({"q_span": [lo, hi], "receipt": receipts})
        del canonical
        if all(header["written_q"]):
            # The writer's device counts cover the model only when this batch is all of it.
            whole = device_counts if (lo, hi) == (0, header["n_q_irr"]) else None
            return _finalize_model(
                path, meta=meta, header=header, basis=basis, device_counts=whole,
                pending_direct=(lo, hi, np.asarray(written_poles, dtype=np.float64), is_first),
            )
        rows_h = np.asarray(written_poles, dtype=np.float64)
        del written_poles
        nq_total = int(header["n_q_irr"])
        ext_int = int(extent)
        hdr_bytes = np.bytes_(_json(header))
        def commit_direct_batch():
            with open_h5_settled(path, "a") as f:
                set_commit_state(f, False)
                if "poles2_ry2" not in f:
                    f.create_dataset("poles2_ry2", shape=(nq_total, ext_int), dtype=np.float64)
                if hi > lo and ext_int > 0:
                    f["poles2_ry2"][lo:hi, :] = rows_h
                if is_first:
                    _write_metadata_h5(f, header)
                _put_h5_dataset(f, "written_q", np.asarray(header["written_q"], np.int8))
                _put_h5_dataset(f, "header_json", hdr_bytes)
                set_commit_state(f, True)
        rank0_transaction(path, stage="tangential.write_direct_batch", write=commit_direct_batch)
        return header
    if previous is None:
        _INFLIGHT_DIGEST_BATCHES.pop(str(Path(path).resolve()), None)
        _invalidate_finalized_digest(path)
        header["direct_extent"] = extent
        est_cols = max(1, int(extent or 0), int(width or 0), int(live or 0))
        expected_bytes = (
            int(header["n_q_irr"]) * int(header["n_mu_logical"]) * int(components)
            * est_cols * 16
        )
        with SlabIO(path, mode="w", mesh=mesh, expected_bytes=expected_bytes) as io:
            _write_metadata(io, header)
            _write_header(io, header)
    # The native contiguous-dataset API requires its parent group to exist.
    # Metadata setup is ordered before opening the collective payload handle.
    def prepare_group():
        with open_h5_settled(path, "a") as f:
            f.require_group(name)
    rank0_transaction(path, stage="tangential.stage_group", write=prepare_group)
    with SlabIO(path, mode="a", mesh=mesh) as io:
        if width:
            io.create_dataset(
                name + "/factor",
                shape=(hi-lo, header["n_mu_logical"], components, width),
                dtype=np.complex128,
                early_alloc=True,
            )
            io.create_dataset(name + "/poles2", shape=(hi-lo, width), dtype=np.float64)
            with timing.section("write_slab"):
                io.write_slab(name + "/poles2", poles2)
                io.write_slab(name + "/factor", canonical, async_contig=True)
        header["written_q"][lo:hi] = [True] * (hi-lo)
        header["K"][lo:hi] = K.tolist()
        header["batches"].append({"lo": lo, "hi": hi, "width": width, "name": name})
        header["construction_receipts"].append({"q_span": [lo, hi], "receipt": receipts})
        _write_metadata(io, header)
        io.write_attr("written_q", np.asarray(header["written_q"], np.int8))
        _write_header(io, header)
    del canonical
    if all(header["written_q"]):
        # The writer's device counts cover the model only when this batch is all of it.
        whole = device_counts if (lo, hi) == (0, header["n_q_irr"]) else None
        return _finalize_model(path, meta=meta, header=header, basis=basis, device_counts=whole)
    return header


def _held_key(header):
    """The SC run's held K-extent key of a model: its sector, CT for both CT factors."""
    sector = header.get("sector")
    return "CT" if sector in ("CT_C", "CT_T") else str(sector)


def _direct_extent(meta, header, live, *, whole):
    """The final column extent when it is known before the first batch lands, else None.

    The whole model in one batch (the scalar constructor's only call): the
    extent the finalizer takes (``_k_extent``, recorded now).  A batch of a q
    range: the SC run's held extent when it covers the batch's K, OR a known
    tight ``pole_budget`` / ``column_bound`` on map 0 / one-shot (avoiding 2x
    staging write + readback; any later batch exceeding this extent falls back
    transparently via :func:`_stage_direct`).
    """
    if whole:
        return _k_extent(meta, header, live, record=True)
    held = getattr(meta, "tangential_k_capacity", None)
    extent = 0 if held is None else int(held.get(_held_key(header), 0))
    if 0 < live <= extent:
        return extent
    recipe = header.get("recipe") or {}
    bound = recipe.get("pole_budget")
    if bound is None:
        bound = header.get("column_bound")
    if bound is not None and live > 0:
        b_int = int(bound)
        if live <= b_int <= max(live + 64, 2 * live):
            if held is not None:
                return _k_extent(meta, header, b_int, record=True)
            return b_int
    return None


class _ShardedRowHash:
    """Strictly O(1)-per-device rank-local SHA-256 row digests for ``write_4d_face``."""

    __slots__ = ("shards", "b_len", "b_loc", "r_loc", "components")

    def __init__(
        self,
        shards: dict[tuple[int, int], np.ndarray],
        *,
        b_len: int,
        b_loc: int,
        r_loc: int,
        components: int,
    ) -> None:
        self.shards = shards
        self.b_len = int(b_len)
        self.b_loc = int(b_loc)
        self.r_loc = int(r_loc)
        self.components = int(components)

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.b_len, self.r_loc * self.components, 32)

    @property
    def nbytes(self) -> int:
        return sum(int(arr.nbytes) for arr in self.shards.values())


def _make_inflight_row_hasher(
    b_len: int,
    nmu: int,
    components: int,
    extent: int,
    *,
    mesh=None,
    n_can: int | None = None,
):
    """Build an ``on_host_buffer`` callback hashing staged ``write_4d_face`` rows to exact SHA-256.

    When ``mesh`` and ``n_can`` are supplied, allocates strictly O(1) per-device
    rank-local buffers ``(b_len, r_loc * components, 32)`` matching
    ``_device_4d_band_blocks`` rather than a full-width ``(b_len, nmu * components, 32)``
    buffer.
    """
    row_bytes = int(extent) * 16
    comp = int(components)
    if mesh is not None and n_can is not None:
        px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
        b_loc = int(n_can) // px
        r_loc = (b_loc + py - 1) // py
        devs = mesh.devices
        dev_coord = {devs[ix, iy]: (ix, iy) for ix in range(px) for iy in range(py)}
        shards = {
            dev_coord[d]: np.zeros((int(b_len), r_loc * comp, 32), np.uint8)
            for d in mesh.local_devices
        }
        sharded_hash = _ShardedRowHash(
            shards, b_len=b_len, b_loc=b_loc, r_loc=r_loc, components=comp,
        )

        def _on_host_buffer_sharded(ik: int, dev_bufs) -> None:
            ik_i = int(ik)
            for glob_b0, n_valid, buf in dev_bufs:
                if n_valid <= 0:
                    continue
                ix, loc_b0 = divmod(int(glob_b0), b_loc)
                iy = loc_b0 // r_loc
                target = shards[(ix, iy)]
                arr_le = (
                    buf if (buf.dtype == _LE_C16 and buf.flags.c_contiguous)
                    else np.ascontiguousarray(buf, dtype=_LE_C16)
                )
                n_rows = int(n_valid) * comp
                mv = memoryview(arr_le.view(np.uint8).ravel())
                dig = _hash_strip_rows(mv, n_rows, row_bytes, b"")
                target[ik_i, :n_rows] = dig

        return sharded_hash, _on_host_buffer_sharded

    row_hash = np.zeros((int(b_len), int(nmu) * comp, 32), np.uint8)

    def _on_host_buffer(ik: int, dev_bufs) -> None:
        for glob_b0, n_valid, buf in dev_bufs:
            if n_valid <= 0:
                continue
            arr_le = (
                buf if (buf.dtype == _LE_C16 and buf.flags.c_contiguous)
                else np.ascontiguousarray(buf, dtype=_LE_C16)
            )
            n_rows = int(n_valid) * comp
            mv = memoryview(arr_le.view(np.uint8).ravel())
            dig = _hash_strip_rows(mv, n_rows, row_bytes, b"")
            row_lo = int(glob_b0) * comp
            row_hash[int(ik), row_lo : row_lo + n_rows] = dig

    return row_hash, _on_host_buffer


def _write_final_batch(
    io, mesh, basis, header, canonical, poles2, K, lo, extent, device_counts=None,
    *, row_hash_out=None,
):
    """One batch into the final datasets at rows ``[lo, lo + b)``: every column written
    (the native provider never fills), exact zeros past the carrier, unit poles past K."""
    spec = P(None, "x", None, "y")
    components = header.get("factor_components", 1)
    nmu = int(header["n_mu_logical"])
    shape = (header["n_q_irr"], nmu, components, int(extent))
    b, written = int(canonical.shape[0]), min(int(canonical.shape[-1]), int(extent))
    poles_h = np.asarray(_replicated_host(poles2), dtype=np.float64)
    k_h = np.asarray(K, dtype=np.int64)
    ext = int(extent)
    rows_h = np.ones((int(poles_h.shape[0]), ext), dtype=np.float64)
    take = min(int(poles_h.shape[-1]), ext)
    if take:
        rows_h[:, :take] = poles_h[:, :take]
    if ext:
        active = np.arange(ext, dtype=np.int64)[None, :] < k_h[:, None]
        rows_h = np.ascontiguousarray(np.where(active, rows_h, 1.0), dtype=np.float64)
    if hasattr(io, "can_write_4d_face") and hasattr(io, "write_4d_face"):
        # Direct _ContigMultiDatasetWriter path: zero-pad extent > written inline in
        # write_4d_face (one contiguous pwrite per q) and hash the staged host buffer
        # in-flight (zero 2nd all_to_all and zero 2nd D2H).
        if io.can_write_4d_face("factor", canonical, offset=(lo, 0, 0, 0), zero_pad_axis3=True):
            row_hash, on_buf = (
                _make_inflight_row_hasher(
                    b, nmu, components, ext, mesh=mesh, n_can=int(canonical.shape[1]),
                )
                if (row_hash_out is not None and ext > 0)
                else (None, None)
            )
            io.write_4d_face(
                "factor",
                canonical,
                offset=(lo, 0, 0, 0),
                zero_pad_axis3=True,
                on_host_buffer=on_buf,
                overlap=True,
            )
            if row_hash is not None:
                row_hash_out.append(row_hash)
            return rows_h
        if written:
            io.write_slab(
                "factor", canonical, offset=(lo, 0, 0, 0),
                global_shape=shape, async_contig=True,
            )
        if ext > written:
            pad = mesh_divisible_shape((b, basis.n_canonical, components, ext - written), mesh, spec)
            io.write_slab(
                "factor", _zeros(mesh, spec, tuple(pad)), offset=(lo, 0, 0, written),
                global_shape=shape, async_contig=True,
            )
        return rows_h
    # Generic SlabIO fallback path (writes poles2_ry2 via PHDF5 then factor via contig/PHDF5).
    io.write_slab("poles2_ry2", rows_h, offset=(lo, 0), global_shape=shape[::3])
    if written:
        io.write_slab(
            "factor", canonical, offset=(lo, 0, 0, 0),
            global_shape=shape, async_contig=True,
        )
    if ext > written:
        pad = mesh_divisible_shape((b, basis.n_canonical, components, ext - written), mesh, spec)
        io.write_slab(
            "factor", _zeros(mesh, spec, tuple(pad)), offset=(lo, 0, 0, written),
            global_shape=shape, async_contig=True,
        )
    return rows_h


def _stage_direct(path, header):
    """Move a direct model's datasets into the staging group (one rank-0 link move);
    its batches become staged batches read at their row offset."""
    name = "staging/direct"
    def move():
        with open_h5_settled(path, "a") as f:
            f.require_group(name)
            f.move("factor", name + "/factor")
            f.move("poles2_ry2", name + "/poles2")
    rank0_transaction(path, stage="tangential.stage_direct", write=move)
    for batch in header["batches"]:
        if batch["name"] is None:
            batch.update(name=name, offset=batch["lo"])
    header["direct_extent"] = None


#: Headroom of the SC run's held pole-column extent over the live Kmax it is
#: set from.  Pre-seeded on map 0 when ``max_iter > 1`` so the map-0 -> map-1
#: DFT-to-QSGW Kmax shift (typically 1-8%) stays inside the held extent and
#: never recompiles store, read, digest, or Sigma-window programs on map 1.
#: One-shot runs leave ``meta.tangential_k_capacity = None`` and use exact Kmax.
_K_HEADROOM = 0.10


def _k_extent(meta, header, live, *, record):
    """The model's pole-column extent: the live Kmax, or the SC run's held one.

    An SC run (``max_iter > 1``) binds ``meta.tangential_k_capacity`` from map 0
    onward (a dict the quadrature session keeps).  Map 0 sets the extent to its
    live Kmax plus :data:`_K_HEADROOM`; later maps keep it while the live Kmax
    fits and grow it (again with headroom) only when it does not, noting the
    growth in ``held["_events"]`` for the SC log.  So a drifting Kmax keeps one
    dataset shape from map 0 onward and every store, read and Sigma program is
    reused on map 1 with zero new compiles.  Columns past each parent's K are
    zero factors and unit poles, as before.  No binding (one-shot): exact live Kmax.
    """
    held = getattr(meta, "tangential_k_capacity", None)
    if held is None:
        return int(live)
    key = _held_key(header)
    before = int(held.get(key, 0))
    if int(live) <= before:
        return before
    if not record:
        return int(live)
    extent = int(np.ceil(int(live) * (1.0 + _K_HEADROOM)))
    if before:
        held.setdefault("_events", []).append(
            f"tangential K extent ({key}): live Kmax {int(live)} exceeds the held "
            f"{before}; grown to {extent}")
    held[key] = extent
    return extent


def model_column_bound(meta, width):
    """An upper bound of the K extent finalization stores for a writer width.

    The SC run's held extent when the width fits it, else the width plus
    :data:`_K_HEADROOM` (``_k_extent`` grows a held extent by that much).
    """
    return max(_k_extent(meta, dict(sector=None), int(width), record=False),
               int(np.ceil(int(width) * (1.0 + _K_HEADROOM))))


#: Per-rank local byte ceiling below which zero buffers are allocated directly
#: via per-shard ``device_put_process_tiles`` (0 XLA compiles).
_HOST_ZERO_TILE_BYTES = 16 << 20


@lru_cache(maxsize=64)
def _zeros_program(mesh, spec, shape):
    def make_zeros():
        return jnp.zeros(shape, jnp.complex128)
    return jax.jit(make_zeros, out_shardings=NamedSharding(mesh, spec))


def _zeros(mesh, spec, shape):
    shape = tuple(int(v) for v in shape)
    sharding = NamedSharding(mesh, spec)
    local_shape = tuple(int(v) for v in sharding.shard_shape(shape))
    if int(np.prod(local_shape, dtype=np.int64)) * 16 <= _HOST_ZERO_TILE_BYTES:
        buf = np.zeros(local_shape, dtype=np.complex128)
        return device_put_process_tiles(shape, sharding, lambda _idx: buf)
    return _zeros_program(mesh, spec, shape)()


@timing.timed("tangential_store.finalize")
def _finalize_model(path, *, meta, header, basis=None, device_counts=None, pending_direct=None):
    """Write the final datasets and commit the census with the digest.

    A direct model (``direct_extent``: its batches landed in the final
    datasets as they were written) skips opening a collective PHDF5 handle
    and folds ``K``, ``poles2_ry2`` (if deferred from the final direct batch),
    ``header_json``, ``final_commit``, and ``set_commit_state`` into ONE
    rank-0 HDF5 commit transaction.  Staged batches are read back one at a
    time into the final datasets; one batch read is admitted here:
    b (16 c N_can ceil(K_max/P_y)/P_x + 24 K_max) bytes per rank.
    """
    basis = meta.mu_basis if basis is None else basis
    mesh = basis.mesh_xy
    components = header.get("factor_components", 1)
    nq, nmu = header["n_q_irr"], header["n_mu_logical"]
    staged = [v for v in header["batches"] if v["name"] is not None]
    direct_ext = header.get("direct_extent")
    max_live = max(header["K"])
    if direct_ext is not None and not staged and int(direct_ext) >= max_live:
        kmax = int(direct_ext)
        held_k = getattr(meta, "tangential_k_capacity", None)
        if held_k is not None:
            h_key = _held_key(header)
            if int(held_k.get(h_key, 0)) < kmax:
                held_k[h_key] = kmax
    else:
        kmax = _k_extent(meta, header, max_live, record=True)
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    if header.get("direct_extent") not in (None, kmax):
        _refuse(f"direct model extent {header['direct_extent']} is not the committed Kmax {kmax}")
    if staged:
        panel = 16*components*basis.n_canonical*((kmax+py-1)//py)/px
        batch_width = max(v["hi"] - v["lo"] for v in staged)
        _admit(_capacity(meta), "finalize", batch_width*(int(panel)+24*kmax),
               device_panel=batch_width*max(int(panel),8*kmax), native_host=True)
    header["Kmax"] = kmax
    header["compact_payload_bytes"] = nq * (16*nmu*components*kmax + 8*kmax + 8)
    if isinstance(path, ResidentSectorModel):
        path.finalize_payload(header, n_canonical=basis.n_canonical)
        # In-process payload: nothing can drift from the header it was built
        # with, so the digest binds the metadata only (no payload rehash; the
        # writer already checked every factor). Files keep the payload digest.
        identity = {k: v for k, v in header.items() if k not in
                    ("digest", "finalized", "batches", "direct_extent")}
        header["digest"] = "resident:" + hashlib.sha256(_json(identity).encode()).hexdigest()
        header["finalized"] = True
        path.header_json = _json(header)
        path.final_commit = header["digest"]
        return _read_header(path)
    staged_hashes = {}
    if staged:
        with SlabIO(path, mode="a", mesh=mesh) as io:
            io.create_dataset(
                "factor", shape=(nq, nmu, components, kmax),
                dtype=np.complex128, early_alloc=bool(kmax > 0),
            )
            io.create_dataset("poles2_ry2", shape=(nq, kmax), dtype=np.float64)
            for batch in staged:
                # Preserve the constructor's admitted q batch through finalization.
                # Kmax is already known from the committed census; no all-q carrier.
                # A batch moved out of the direct datasets (_stage_direct) is read
                # at its row offset there.
                lo, hi, at = batch["lo"], batch["hi"], int(batch.get("offset", 0))
                spec = P(None, "x", None, "y")
                read_shape = mesh_divisible_shape(
                    (hi-lo, basis.n_canonical, components, kmax), mesh, spec)
                if kmax == 0:
                    continue
                with timing.section("staging_read_and_padding"):
                    if batch["width"]:
                        factor = io.read_slab(batch["name"] + "/factor",
                            shape=read_shape, offset=(at, 0, 0, 0), partition_spec=spec)
                        poles_h = np.asarray(io.read_slab(batch["name"] + "/poles2",
                            shape=(hi-lo, kmax), offset=(at, 0), partition_spec=P(),
                            as_numpy=True), dtype=np.float64)
                    else:
                        factor = _zeros(mesh, spec, tuple(read_shape))
                        poles_h = np.ones((hi-lo, kmax), dtype=np.float64)
                    poles_h = _live_poles_host(poles_h, np.asarray(header["K"][lo:hi], np.int64))
                with timing.section("write_slab"):
                    io.write_slab("poles2_ry2", poles_h, offset=(lo, 0), global_shape=(nq, kmax))
                    io.write_slab(
                        "factor", factor, offset=(lo, 0, 0, 0),
                        global_shape=(nq, nmu, components, kmax), async_contig=True,
                    )
                # Hash the just-written batch while SlabIO's async writer drains it.
                with timing.section("host_digest_hashing"):
                    staged_hashes[lo] = (
                        hi,
                        *_hash_factor_batch(
                            factor, poles_h, nmu=nmu,
                            components=components, kmax=kmax, mesh=mesh),
                    )
                with timing.section("sync_writes"):
                    io.sync_writes()
                del factor, poles_h
    direct_entry = _INFLIGHT_DIGEST_BATCHES.pop(str(Path(path).resolve()), None)
    if staged:
        batch_map = staged_hashes
    elif direct_entry is not None and direct_entry["extent"] == kmax:
        batch_map = direct_entry["batches"]
    else:
        batch_map = {}
    inflight = _finish_inflight_digest(header, batch_map, mesh)
    if inflight is None:
        if pending_direct is not None:
            # Cross-process direct resume fallback: flush deferred poles/metadata so
            # _model_digest sees a complete, committed file on disk before hashing.
            p_lo, p_hi, p_rows, write_meta = pending_direct
            pre_hdr = np.bytes_(_json(header))
            def flush_pre_digest():
                with open_h5_settled(path, "a") as f:
                    set_commit_state(f, False)
                    if "poles2_ry2" not in f:
                        f.create_dataset("poles2_ry2", shape=(nq, kmax), dtype=np.float64)
                    if p_hi > p_lo and kmax > 0:
                        f["poles2_ry2"][p_lo:p_hi, :] = p_rows
                    if write_meta:
                        _write_metadata_h5(f, header)
                    _put_h5_dataset(f, "written_q", np.asarray(header["written_q"], np.int8))
                    _put_h5_dataset(f, "header_json", pre_hdr)
                    set_commit_state(f, True)
            rank0_transaction(path, stage="tangential.finalize.pre_digest", write=flush_pre_digest)
            pending_direct = None
        header["digest"] = _model_digest(
            path, header, mesh, capacity=_capacity(meta), device_counts=device_counts)
    else:
        header["digest"] = inflight
    # Set finalized on ALL ranks before rank0_transaction so every rank returns the
    # identical finalized header directly in memory without a redundant read-back.
    header["finalized"] = True
    hdr_json_str = _json(header)
    hdr_bytes = np.bytes_(hdr_json_str)
    def finish():
        with open_h5_settled(path, "a") as f:
            set_commit_state(f, False)
            if pending_direct is not None:
                p_lo, p_hi, p_rows, write_meta = pending_direct
                if "poles2_ry2" not in f:
                    f.create_dataset("poles2_ry2", shape=(nq, kmax), dtype=np.float64)
                if p_hi > p_lo and kmax > 0:
                    f["poles2_ry2"][p_lo:p_hi, :] = p_rows
                if write_meta:
                    _write_metadata_h5(f, header)
                _put_h5_dataset(f, "written_q", np.asarray(header["written_q"], np.int8))
            if "staging" in f:
                del f["staging"]
            _put_h5_dataset(f, "K", np.asarray(header["K"], np.int64))
            _put_h5_dataset(f, "header_json", hdr_bytes)
            _put_h5_dataset(f, "final_commit", np.bytes_(header["digest"]))
            set_commit_state(f, True)
            f.flush()
        try:
            fd = os.open(os.fspath(path), os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        except OSError:
            pass
    with timing.section("finalisation"):
        rank0_transaction(path, stage="tangential.finalize", write=finish)
        _record_finalized_digest(path, header["digest"])
        return json.loads(hdr_json_str)


#: Payload digests rank 0 computed while finalizing or validating a model file,
#: keyed by the file's generation (resolved path, inode, size, mtime_ns, ctime_ns).
#: Bounded to ``_FINALIZED_DIGESTS_MAX`` entries (FIFO/LRU eviction).
#: An SC map's Sigma or band-tail stage validates the model its own constructor
#: finalized seconds earlier; an unchanged generation reuses that digest instead
#: of a second full payload read and hash (Si32: ~1.15 s; Si64: ~5 s; Si128: ~9 s).
#: Stage-boundary hooks clear ``_INFLIGHT_DIGEST_BATCHES`` while retaining the
#: bounded generation-keyed ``_FINALIZED_DIGESTS`` table so screening -> Sigma
#: never pays a redundant CPU SHA-256 sweep. Any rewrite changes the generation
#: key (and in-process overwrites explicitly invalidate it), and a file from
#: another process is hashed once.
_FINALIZED_DIGESTS_MAX = 64
_FINALIZED_DIGESTS: dict = {}
#: Per-path in-flight canonical row digests accumulated during direct writes so
#: ``_finalize_model`` never re-reads the factor dataset it just wrote.
_INFLIGHT_DIGEST_BATCHES: dict = {}


@lru_cache(maxsize=None)
def _gather_k_rows_for_hash(mesh):
    """Volume-preserving y-axis ``all_to_all`` so every rank holds 1/P rows with all K columns."""
    from jax import shard_map
    py = int(mesh.shape["y"])
    in_spec = P(None, "x", None, "y")
    out_spec = P(None, ("x", "y"), None, None)

    def body(a):
        if py == 1:
            return a
        pad_m = (-int(a.shape[1])) % py
        if pad_m:
            a = jnp.pad(a, ((0, 0), (0, pad_m), (0, 0), (0, 0)))
        return lxkit.all_to_all(a, "y", split_axis=1, concat_axis=3, tiled=True)

    return jax.jit(shard_map(body, mesh=mesh, in_specs=in_spec, out_specs=out_spec, check_vma=False))


_HASH_STRIP_BYTES = 256 << 20
_GATHER_HASH_STRIP_BYTES = 64 << 20
_LE_C16 = np.dtype("<c16")


@lru_cache(maxsize=16)
def _all_gather_row_hashes_fn(mesh):
    """Gather rank-local ``(1, 1, dq, r_loc*comp, 8)`` uint32 SHA-256 chunks across ``('x', 'y')``."""
    from jax import shard_map

    def body(local_chunk):
        return jax.lax.all_gather(local_chunk, ("x", "y"), axis=0, tiled=True)

    return jax.jit(
        shard_map(
            body,
            mesh=mesh,
            in_specs=P("x", "y", None, None, None),
            out_specs=P(),
            check_vma=False,
        ),
    )


def _hash_row_range(mv, start_row: int, stop_row: int, row_bytes: int, zero_tail: bytes) -> bytes:
    """Hash ``[start_row, stop_row)`` rows of ``mv`` with SHA-256 (GIL-releasing in OpenSSL)."""
    sha256 = hashlib.sha256
    base = start_row * row_bytes
    end = stop_row * row_bytes
    if zero_tail:
        out = []
        for off in range(base, end, row_bytes):
            h = sha256(mv[off:off + row_bytes])
            h.update(zero_tail)
            out.append(h.digest())
        return b"".join(out)
    return b"".join(
        sha256(mv[off:off + row_bytes]).digest()
        for off in range(base, end, row_bytes)
    )


def _hash_strip_rows(mv, n_rows_total: int, row_bytes: int, zero_tail: bytes) -> np.ndarray:
    """Return ``(n_rows_total, 32)`` ``uint8`` SHA-256 row digests, threaded for large strips."""
    if n_rows_total <= 0:
        return np.zeros((0, 32), dtype=np.uint8)
    n_workers = min(8, os.cpu_count() or 1)
    if n_workers > 1 and n_rows_total >= 128 and n_rows_total * row_bytes >= (1 << 20):
        step = -(-n_rows_total // n_workers)
        ranges = [
            (lo, min(lo + step, n_rows_total))
            for lo in range(0, n_rows_total, step)
        ]
        parts = _host_pool_map(
            lambda r: _hash_row_range(mv, r[0], r[1], row_bytes, zero_tail),
            ranges,
            workers=len(ranges),
        )
        buf = b"".join(parts)
    else:
        buf = _hash_row_range(mv, 0, n_rows_total, row_bytes, zero_tail)
    return np.frombuffer(buf, dtype=np.uint8).reshape(n_rows_total, 32)


def _hash_factor_batch(factor, poles_host, *, nmu, components, kmax, mesh):
    """Canonical per-row SHA-256 digests (``uint8``) for one ``[b, n_can, comp, K_cap]`` batch.

    Streams each addressable shard in ``<= 256 MiB`` host strips without a second
    full host copy and threads SHA-256 over ``memoryview`` slices.
    """
    b_len = int(factor.shape[0])
    poles_h = np.ascontiguousarray(poles_host[:, :kmax], dtype="<f8")
    if kmax == 0:
        return None, poles_h
    n_can = int(factor.shape[1])
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    m_blk = n_can // px
    m_sub = (m_blk + (-m_blk) % py) // py
    written = min(int(factor.shape[-1]), kmax)
    zero_tail = bytes((kmax - written) * 16) if kmax > written else b""
    gathered = _gather_k_rows_for_hash(mesh)(factor)
    row_hash = np.zeros((b_len, nmu * components, 32), np.uint8)
    row_bytes = written * 16
    zero_digest = (
        np.frombuffer(hashlib.sha256(zero_tail).digest(), dtype=np.uint8)
        if written == 0 else None
    )
    for shard in gathered.addressable_shards:
        if shard.replica_id != 0:
            continue
        s0 = shard.index[1].start or 0
        if py == 1:
            mu0 = s0
            rows_n = max(0, min(int(shard.data.shape[1]), nmu - mu0))
        else:
            rx, ry = divmod(s0 // m_sub, py)
            i_loc = ry * m_sub
            mu0 = rx * m_blk + i_loc
            rows_n = max(0, min(m_sub, m_blk - i_loc, nmu - mu0))
        if written == 0:
            if rows_n > 0:
                row_lo = mu0 * components
                row_hash[:, row_lo:row_lo + rows_n * components] = zero_digest
            continue
        sdata = shard.data
        # Ensure strip_cap_bytes never splits across component or pole axes (axes 2/3)
        # while remaining strictly a function of global sdata.shape (identical on all ranks).
        row_full_bytes = max(16, int(sdata.shape[2]) * int(sdata.shape[3]) * int(sdata.dtype.itemsize))
        strip_cap = max(_HASH_STRIP_BYTES, row_full_bytes)
        full_bytes = int(np.prod(sdata.shape, dtype=np.int64)) * int(sdata.dtype.itemsize)
        if rows_n <= 0 and full_bytes <= strip_cap:
            continue
        for _c_idx, _n_chunks, pos_t, sub_cnt, host_chunk in iter_device_shard_strips(
            sdata, strip_cap_bytes=strip_cap, dtype=_LE_C16
        ):
            if rows_n <= 0:
                del host_chunk
                continue
            q0, r0 = int(pos_t[0]), int(pos_t[1])
            dq_n = int(sub_cnt[0])
            dr_n = min(int(sub_cnt[1]), rows_n - r0)
            if dr_n <= 0:
                del host_chunk
                continue
            q1 = q0 + dq_n
            strip = host_chunk[:, :dr_n, :, :written]
            if strip.dtype != _LE_C16 or not strip.flags.c_contiguous:
                strip = np.ascontiguousarray(strip, dtype=_LE_C16)
            n_strip_rows = dr_n * components
            mv = memoryview(strip.view(np.uint8).ravel())
            dig = _hash_strip_rows(mv, dq_n * n_strip_rows, row_bytes, zero_tail)
            dig = dig.reshape(dq_n, n_strip_rows, 32)
            row_lo = (mu0 + r0) * components
            row_hash[q0:q1, row_lo:row_lo + n_strip_rows] = dig
            del mv, strip, dig, host_chunk
    del gathered
    return row_hash, poles_h


def _record_inflight_batch(
    path, extent, lo, hi, factor, poles_host, *, nmu, components, mesh,
    precomputed_row_hash=None,
):
    _maybe_register_tangential_cache_hook()
    key = str(Path(path).resolve())
    entry = _INFLIGHT_DIGEST_BATCHES.get(key)
    if entry is None or entry["extent"] != int(extent):
        entry = {"extent": int(extent), "batches": {}}
        _INFLIGHT_DIGEST_BATCHES[key] = entry
    kmax = int(extent)
    if precomputed_row_hash is not None:
        poles_h = np.ascontiguousarray(poles_host[:, :kmax], dtype="<f8")
        row_hash = None if kmax == 0 else precomputed_row_hash
    else:
        row_hash, poles_h = _hash_factor_batch(
            factor, poles_host, nmu=nmu, components=components, kmax=kmax, mesh=mesh)
    entry["batches"][int(lo)] = (int(hi), row_hash, poles_h)


def _finish_inflight_digest(header, batches_by_lo, mesh):
    """Combine in-flight batch row hashes into the exact ``_model_digest`` SHA-256, or None if incomplete."""
    identity = {k: v for k, v in header.items() if k not in
                ("digest", "finalized", "batches", "direct_extent")}
    digest = hashlib.sha256(_json(identity).encode())
    nq, nmu, kmax = header["n_q_irr"], header["n_mu_logical"], header["Kmax"]
    components = header.get("factor_components", 1)
    if kmax == 0:
        empty_row = hashlib.sha256(b"").digest() * (nmu * components)
        for _ in range(nq):
            digest.update(empty_row)
        return digest.hexdigest()
    pos = 0
    ordered = []
    while pos < nq:
        entry = batches_by_lo.get(pos)
        if entry is None:
            return None
        hi, rh, ph = entry
        if hi <= pos or rh is None:
            return None
        ordered.append((pos, hi, rh, ph))
        pos = hi
    if pos != nq:
        return None
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    sh_in = NamedSharding(mesh, P("x", "y", None, None, None))
    with timing.section("digest_reduction"):
        for _lo_b, _hi_b, rh, ph in ordered:
            poles_b = np.ascontiguousarray(ph, dtype="<f8")
            if isinstance(rh, _ShardedRowHash):
                b_len = rh.b_len
                b_loc = rh.b_loc
                r_loc = rh.r_loc
                comp = rh.components
                gathered_row_bytes_q = max(1, px * py * r_loc * comp * 32)
                q_chunk = max(1, min(b_len, _GATHER_HASH_STRIP_BYTES // gathered_row_bytes_q))
                gather_fn = _all_gather_row_hashes_fn(mesh) if (px * py > 1) else None
                for q0 in range(0, b_len, q_chunk):
                    q1 = min(q0 + q_chunk, b_len)
                    dq = q1 - q0
                    if gather_fn is None:
                        gathered_u8 = np.ascontiguousarray(rh.shards[(0, 0)][q0:q1], dtype=np.uint8)
                    else:
                        def _tile(idx, _rh=rh, _q0=q0, _q1=q1):
                            ix = int(idx[0].start or 0)
                            iy = int(idx[1].start or 0)
                            sl = np.ascontiguousarray(_rh.shards[(ix, iy)][_q0:_q1], dtype=np.uint8)
                            return sl.view(np.uint32)[None, None]

                        sharded = device_put_process_tiles(
                            (px, py, dq, r_loc * comp, 8), sh_in, _tile,
                        )
                        try:
                            gathered_dev = gather_fn(sharded)
                            try:
                                gathered_u8 = np.ascontiguousarray(
                                    _replicated_host(gathered_dev),
                                ).view(np.uint8)
                            finally:
                                if isinstance(gathered_dev, jax.Array) and not gathered_dev.is_deleted():
                                    gathered_dev.delete()
                        finally:
                            if isinstance(sharded, jax.Array) and not sharded.is_deleted():
                                sharded.delete()
                    # Gathered order across ('x', 'y') is ix * py + iy, matching
                    # glob_b0 = ix * b_loc + iy * r_loc; drop per-x pad past b_loc then past nmu.
                    by_q = (
                        gathered_u8.reshape(px, py, dq, r_loc, comp, 32)
                        .transpose(2, 0, 1, 3, 4, 5)
                        .reshape(dq, px, py * r_loc, comp, 32)[:, :, :b_loc, :, :]
                        .reshape(dq, px * b_loc, comp, 32)[:, :nmu, :, :]
                    )
                    for dq_i in range(dq):
                        digest.update(np.ascontiguousarray(by_q[dq_i]).tobytes())
                        digest.update(poles_b[q0 + dq_i : q0 + dq_i + 1].tobytes())
                    del by_q, gathered_u8
            else:
                # Full-width (b_len, nmu * comp, 32) uint8 arrays (e.g. _hash_factor_batch).
                # Each row belongs to a unique rank (disjoint non-zero entries), so viewing
                # contiguous 32-byte uint8 digests as 8 uint32 words reduces in 1x bytes.
                b_len = int(rh.shape[0])
                row_bytes_q = max(1, int(rh.shape[1]) * 32)
                q_chunk = max(1, min(b_len, _HASH_STRIP_BYTES // row_bytes_q))
                for q0 in range(0, b_len, q_chunk):
                    q1 = min(q0 + q_chunk, b_len)
                    sub = np.ascontiguousarray(rh[q0:q1], dtype=np.uint8)
                    red = psum_replicate(sub.view(np.uint32), mesh).view(np.uint8)
                    for dq_i in range(q1 - q0):
                        digest.update(red[dq_i].tobytes())
                        digest.update(poles_b[q0 + dq_i : q0 + dq_i + 1].tobytes())
    return digest.hexdigest()


def _file_generation(path):
    stat = Path(path).stat()
    return (str(Path(path).resolve()), stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def _invalidate_finalized_digest(path) -> None:
    """Drop any cached finalized digest entries for ``path`` when it is overwritten in-process."""
    if not _FINALIZED_DIGESTS:
        return
    try:
        resolved = str(Path(path).resolve())
    except OSError:
        return
    for gen in [k for k in _FINALIZED_DIGESTS if isinstance(k, tuple) and k and k[0] == resolved]:
        _FINALIZED_DIGESTS.pop(gen, None)


def _record_finalized_digest(path, digest):
    """Remember the payload digest on rank 0 for the file generation just finalized or validated."""
    if process_rank() != 0:
        return
    try:
        _maybe_register_tangential_cache_hook()
        gen = _file_generation(path)
        _FINALIZED_DIGESTS.pop(gen, None)
        while len(_FINALIZED_DIGESTS) >= _FINALIZED_DIGESTS_MAX:
            _FINALIZED_DIGESTS.pop(next(iter(_FINALIZED_DIGESTS)))
        _FINALIZED_DIGESTS[gen] = digest
    except OSError:
        pass


def _finalized_digest_current(path, digest):
    """Whether ``path`` is still the generation finalized or validated here with ``digest``.

    Rank 0 decides and every rank takes its verdict, so the payload re-hash
    that follows a False is entered by all ranks or none (INVARIANTS 21).
    """
    from jax.experimental import multihost_utils
    verdict = np.zeros(1, dtype=np.int32)
    if process_rank() == 0:
        try:
            gen = _file_generation(path)
            hit = _FINALIZED_DIGESTS.get(gen) == digest
            if hit:
                # Refresh LRU position on hit.
                val = _FINALIZED_DIGESTS.pop(gen)
                _FINALIZED_DIGESTS[gen] = val
            verdict[0] = int(hit)
        except OSError:
            verdict[0] = 0
    return bool(np.asarray(multihost_utils.broadcast_one_to_all(verdict))[0])


def _covering_windows(total, span):
    """``(start, first_new)`` of ``span``-wide windows covering ``range(total)``.

    The last window is shifted back to end at ``total``, so every window has
    one shape; ``first_new`` is its first index no earlier window covered.
    """
    starts = list(range(0, total, span))
    if total > span:
        starts[-1] = total - span
    return [(start, 0 if i == 0 else starts[i - 1] + span - start)
            for i, start in enumerate(starts)]


@timing.timed("tangential_store.digest")
def _model_digest(path, header, mesh, *, capacity, device_counts=None):
    """Grid-independent SHA256 of metadata and canonical row digests.

    Read a bounded q batch and column panel through SlabIO. Each canonical row
    hash is updated in column order, so neither column partition nor mesh
    changes the digest. Only row hashes (32 bytes per centroid) are exchanged.
    """
    _check_io_capacity(capacity,mesh,header)
    identity = {k:v for k,v in header.items() if k not in
                ("digest", "finalized", "batches", "direct_extent")}
    digest = hashlib.sha256(_json(identity).encode())
    nmu, kmax = header["n_mu_logical"], header["Kmax"]
    components = header.get("factor_components", 1)
    ncan = ((nmu + int(mesh.size)-1)//int(mesh.size))*int(mesh.size)
    column_cap = max(1, (kmax + int(mesh.shape["y"])-1)//int(mesh.shape["y"]))
    # One panel shape per model: an SC run holds Kmax (``_k_extent``), and
    # the last parent batch and column panel are shifted back to overlap
    # their predecessors. An overlapped parent or column is validated twice
    # and hashed once.
    width = min(kmax, column_cap)
    panel = 16*components*ncan*width//int(mesh.shape["x"])
    batch_limit = min(int(mesh.size), header["n_q_irr"])
    _admit(capacity, "digest", batch_limit*(panel+8*kmax+256*nmu*components),
           batch_limit*(panel+24*kmax), host_payload=batch_limit*panel,
           device_panel=batch_limit*panel,
           host_metadata=batch_limit*(256*nmu*components+8*kmax), native_host=True)
    reduced = []
    with open_tangential_model(path, mesh_xy=mesh) as io:
        for q0, q_new in _covering_windows(header["n_q_irr"], batch_limit):
            q1 = q0+batch_limit
            batch = q1-q0
            active_counts = np.asarray(header["K"][q0:q1], np.int64)
            if kmax == 0:
                if np.any(active_counts != 0):
                    _refuse("nonzero K in empty model")
                for _ in range(q_new, batch):
                    digest.update(hashlib.sha256(b"").digest() * (nmu*components))
                continue
            with timing.section('pole_read'):
                poles = io.read_slab("poles2_ry2", shape=(batch,kmax), offset=(q0,0), partition_spec=P())
                host_poles = np.asarray(poles)
            for row, count in zip(host_poles, active_counts):
                if np.any(np.diff(row[:count]) < 0):
                    _refuse("active poles are unsorted across column panels")
            shard_hashers: dict[int, list[list]] = {}
            local_bad = False
            n_q_new = max(0, batch - q_new)
            for c0, c_new in _covering_windows(kmax, width):
                c1 = c0+width
                with timing.section('factor_read_and_validation'):
                    b = io.read_slab("factor", shape=(batch,ncan,components,width), offset=(q0,0,0,c0),
                                     partition_spec=P(None,"x",None,None))
                    counts = np.clip(active_counts-c0, 0, width)
                    if b.dtype != np.complex128 or host_poles[:, c0:c1].dtype != np.float64:
                        _refuse(f"dtypes {(b.dtype, host_poles.dtype, counts.dtype)}")
                    if np.any(counts < 0) or np.any(counts > width):
                        _refuse("K outside factor column capacity")
                    if not _poles_valid_host(host_poles[:, c0:c1], counts):
                        _refuse_invalid([False])
                with timing.section('host_digest_hashing'):
                    inactive_qs = np.flatnonzero(counts < width)
                    for shard in b.addressable_shards:
                        if shard.replica_id != 0:
                            continue
                        start = shard.index[1].start or 0
                        local = np.asarray(shard.data)
                        if not np.all(np.isfinite(local)):
                            local_bad = True
                        elif inactive_qs.size:
                            for iq in inactive_qs:
                                if np.any(local[iq, :, :, int(counts[iq]):] != 0):
                                    local_bad = True
                                    break
                        rows_n = max(0, min(local.shape[1], nmu - start))
                        if n_q_new > 0 and rows_n > 0:
                            n_rows = rows_n * components
                            row_bytes = (width - c_new) * 16
                            chunk = np.ascontiguousarray(
                                local[q_new:batch, :rows_n, :, c_new:], dtype="<c16")
                            mv = memoryview(chunk.view(np.uint8).ravel())
                            q_lists = shard_hashers.get(start)
                            if q_lists is None:
                                sha256 = hashlib.sha256
                                shard_hashers[start] = [
                                    [sha256(mv[off:off + row_bytes])
                                     for off in range(
                                         dq * n_rows * row_bytes,
                                         (dq + 1) * n_rows * row_bytes,
                                         row_bytes)]
                                    if row_bytes else [sha256() for _ in range(n_rows)]
                                    for dq in range(n_q_new)
                                ]
                            elif row_bytes:
                                for dq in range(n_q_new):
                                    h_row = q_lists[dq]
                                    base = dq * n_rows * row_bytes
                                    for r, hasher in enumerate(h_row):
                                        off = base + r * row_bytes
                                        hasher.update(mv[off:off + row_bytes])
                    shard = local = None
                    del b
            row_hash = np.zeros((batch, nmu*components + 1, 32), np.uint32)
            for start, q_lists in shard_hashers.items():
                row_lo = start * components
                for dq, h_row in enumerate(q_lists):
                    if h_row:
                        buf = b"".join(h.digest() for h in h_row)
                        row_hash[q_new + dq, row_lo:row_lo + len(h_row)] = (
                            np.frombuffer(buf, np.uint8).reshape(len(h_row), 32))
            if local_bad:
                row_hash[0, -1, 0] = np.uint32(1)
            # Reduced once for every batch after the loop (one exchange, not one per batch).
            reduced.append((row_hash, host_poles, q_new, batch))
    if reduced:
        with timing.section('digest_reduction'):
            row_hashes = psum_replicate(np.stack([r[0] for r in reduced]), mesh)
            if int(row_hashes[:, 0, -1, 0].sum()) > 0:
                _refuse_invalid([False])
            # Preserve the original q-major row-hashes then poles byte stream.
            for row_hash, (_, host_poles, q_new, batch) in zip(row_hashes, reduced):
                for q in range(q_new, batch):
                    digest.update(row_hash[q, :-1].astype(np.uint8).tobytes())
                    digest.update(np.asarray(host_poles[q:q+1], dtype="<f8").tobytes())
    return digest.hexdigest()


def _model_metadata(path, expected_identity):
    """Every metadata check of ``validate_tangential_model``; return the header."""
    header = _read_header(path)
    _check_identity(header["identity"], expected_identity)
    if disk_name(header["schema"]) != SCHEMA or not header["finalized"] or not all(header["written_q"]):
        _refuse("missing final tangential commit or incomplete q census")
    sector = header.get("sector")
    components = header.get("factor_components", 1)
    if sector is not None:
        if (sector not in ("CC", "TT", "CT_C", "CT_T") or header["nspinor"] != 4
                or components != (3 if sector in ("TT", "CT_T") else 1)
                or "capacity_geometry" not in header):
            _refuse("invalid sector endpoint metadata")
    elif components != 1:
        _refuse("component factors require an explicit sector identity")
    qt = tangential_qirr_tables(header)
    validate_qirr_tables(qt, header["n_q_irr"], header["n_mu_logical"])
    if isinstance(path, ResidentSectorModel):
        # One in-process copy: the typed tables have no second record to
        # drift from; the payload extents and commit must still agree.
        if (path.logical("factor") != (header["n_q_irr"], header["n_mu_logical"],
                                       components, header["Kmax"])
                or path.logical("poles2_ry2") != (header["n_q_irr"], header["Kmax"])
                or path.final_commit != header["digest"]):
            _refuse("resident model payload/commit mismatch")
    else:
        with open_h5_settled(path, "r") as f:
            for name, shape, dtype in (
                ("factor", (header["n_q_irr"],header["n_mu_logical"],header.get("factor_components",1),header["Kmax"]), np.complex128),
                ("poles2_ry2", (header["n_q_irr"],header["Kmax"]), np.float64),
                ("K", (header["n_q_irr"],), np.int64)):
                if name not in f or f[name].shape != shape or f[name].dtype != dtype or f[name].chunks is not None:
                    _refuse(f"dataset {name} shape/dtype/contiguity mismatch")
            if "final_commit" not in f or f["final_commit"][()].decode() != header["digest"]:
                _refuse("missing or inconsistent final commit")
            if not np.array_equal(f["K"][:], header["K"]) or not np.array_equal(f["written_q"][:],header["written_q"]):
                _refuse("count/completion metadata mismatch")
            for key in _TABLE_KEYS:
                if not np.array_equal(f["qirr/"+key][:], np.asarray(header["qirr"][key])):
                    _refuse(f"typed qirr metadata changed: {key}")
            if (not np.array_equal(f["q_irr_full_idx"][:], header["q_irr_full_idx"])
                    or int(f["qirr/n_sym_spatial"][()]) != header["qirr"]["n_sym_spatial"]):
                _refuse("typed parent or operation-count metadata changed")
            for key, expected in header["operations"].items():
                actual = f["operations/"+key][()]
                if key == "typing_source":
                    actual = actual.decode()
                if not np.array_equal(actual, expected):
                    _refuse(f"typed operation metadata changed: {key}")
    return header


def validate_tangential_model(path, *, expected_identity, mesh_xy, capacity=None):
    """Refuse partial, stale, malformed or changed payload; return header.

    Validation is collective and bounded to one irreducible parent face. It
    verifies storage integrity, not the constructor's physical gate claims.
    With capacity=None only metadata is checked and the returned ephemeral
    validation_receipt explicitly says NOT_MEASURED; tensor readers and
    restart membership refuse that receipt. Production callers supply the
    map ledger with bound caller lifetimes. No receipt is appended to disk.
    """
    error = None
    try:
        header = (_model_metadata(path, expected_identity)
                  if isinstance(path, ResidentSectorModel) else
                  rank0_read(path, stage="tangential_model/metadata/read",
                             read=lambda: _model_metadata(path, expected_identity)))
    except Exception as exc:
        error = exc
    agree_io_refusal(error, path=path, stage="tangential_model/metadata")
    if capacity is None:
        # No tensor allocation is permitted without admission. This receipt
        # must not be mistaken for payload authentication by a restart caller.
        return dict(header, validation_receipt={"status":"NOT_MEASURED",
                    "scope":"metadata only; payload digest not authenticated"})
    if isinstance(path, ResidentSectorModel):
        return header  # bound by object identity and final_commit above
    if _finalized_digest_current(path, header["digest"]):
        return header  # rank 0 hashed exactly this file generation when finalized or previously validated
    if _model_digest(path, header, mesh_xy, capacity=capacity) != header["digest"]:
        _refuse("model payload/identity digest mismatch")
    _record_finalized_digest(path, header["digest"])
    return header


def write_tangential_sector_manifest(path, *, models, bank, identity, receipts, mesh_xy):
    """Publish one immutable handle only after all four endpoint stores close.

    ``models`` maps CC/TT/CT_C/CT_T to (path, finalized header). The bank
    supplies the independently retained W_infinity-V constant in physical Ry.
    This small manifest binds resources; bulk reads keep their SlabIO owner.
    """
    if set(models) != {'CC','TT','CT_C','CT_T'}:
        _refuse('sector publication requires CC, TT and both CT endpoints')
    handles={}
    for sector,(filename,header) in models.items():
        _check_identity(header['identity'],identity)
        if (not header.get('finalized') or header.get('sector')!=sector or not header.get('digest')
                or not header.get('ordered')
                or header['recipe'].get('operator_realization')!='raw-sector-endpoint-v1'):
            _refuse(f'unfinalized or mistyped sector {sector}')
        handles[sector]=dict(path=(filename if isinstance(filename,ResidentSectorModel)
                                   else str(Path(filename).resolve())),identity=identity,
                             digest=header['digest'],K=header['K'])
    left,right=models['CT_C'][1],models['CT_T'][1]
    for key in ('K','Kmax','q_irr_full_idx','ordered'):
        if _json(left.get(key))!=_json(right.get(key)):
            _refuse(f'CT endpoint publication disagrees on {key}')
    bank_header=validate_tangential_bank(bank['path'],expected_identity=identity,
                              mesh_xy=mesh_xy,require_complete=True)
    if isinstance(bank['path'],ResidentBankPayload):
        # The resident payload is released after construction; the Sigma
        # consumer's W_infinity-V constant is published to its own file.
        constant=write_bank_constant(bank['path'],Path(path).with_name('constant.h5'),
                                     header=bank_header,mesh_xy=mesh_xy)
    else:
        constant=dict(path=str(Path(bank['path']).resolve()),identity=identity,field='constant')
    content=dict(schema=SECTOR_SCHEMA,representation='sector-ordered-ph',identity=identity,
        operator_realization='raw-sector-endpoint-v1',
        sectors=handles,constant=constant,construction=receipts)
    digest=hashlib.sha256(_json(content).encode()).hexdigest()
    header=dict(content,digest=digest)
    path=Path(path)
    def publish():
        if path.exists():
            _refuse('finalized sector manifests are immutable')
        atomic_write_text(path, _json(header)+'\n')
    rank0_transaction(path,stage='tangential.sector_manifest',write=publish)
    return dict(path=str(path.resolve()),identity=identity,digest=digest,
                representation=header['representation'],sectors=handles,constant=content['constant'])


def validate_tangential_sector_manifest(path, *, expected_identity, mesh_xy, capacity=None,
                                         resident=None):
    """Authenticate the manifest and each bound current-map model resource.

    ``resident`` maps sectors to this process's ResidentSectorModel objects;
    each must be the one the manifest names, and it replaces that name in the
    returned sector handles.
    """
    header=None
    error=None
    try:
        header=rank0_read_payload(
            path, stage='tangential.sector_manifest.read',
            read=lambda: json.loads(Path(path).read_text()),
            mesh=mesh_xy,
        )
    except Exception as exc:
        error=exc
    agree_io_refusal(error,path=path,stage='tangential.sector_manifest.read')
    _check_identity(header.get('identity'),expected_identity)
    if (disk_name(header.get('schema'))!=SECTOR_SCHEMA or header.get('representation')!='sector-ordered-ph'
            or header.get('operator_realization')!='raw-sector-endpoint-v1'):
        _refuse('unsupported sector manifest')
    content={k:v for k,v in header.items() if k!='digest'}
    if hashlib.sha256(_json(content).encode()).hexdigest()!=header.get('digest'):
        _refuse('sector manifest digest mismatch')
    if set(header.get('sectors',{}))!={'CC','TT','CT_C','CT_T'}:
        _refuse('incomplete sector manifest')
    model_headers={}
    for sector,handle in header['sectors'].items():
        _check_identity(handle['identity'],expected_identity)
        if sector in (resident or {}):
            if str(resident[sector])!=handle['path']:
                _refuse(f'resident sector model is not the published {sector}')
            handle['path']=resident[sector]
        model=validate_tangential_model(handle['path'],expected_identity=expected_identity,
                                        mesh_xy=mesh_xy,capacity=capacity)
        if (model.get('sector')!=sector or not model.get('ordered')
                or model['recipe'].get('operator_realization')!='raw-sector-endpoint-v1'
                or model['digest']!=handle['digest']
                or model['K']!=handle['K']):
            _refuse(f'sector manifest binding mismatch: {sector}')
        model_headers[sector]=model
    constant=header['constant']
    _check_identity(constant['identity'],expected_identity)
    if constant['field']!='constant':
        _refuse('sector constant must name W_infinity-V')
    read_bank_constant_header(constant,mesh_xy=mesh_xy)
    return dict(header,model_headers=model_headers)


def tangential_qirr_tables(header):
    """Return the existing symmetry-service table in canonical logical order.

    Runtime endpoint packing/locality certification stays with mu_basis and
    symmetry_maps; the store never invents a second star-action table.
    """
    return QirrTables(
        **{k:np.asarray(header["qirr"][k]) for k in _TABLE_KEYS},
        n_sym_spatial=header["qirr"]["n_sym_spatial"]).canonical()


def _require_finalized_model_header(header, role):
    if header.get("validation_receipt", {}).get("status") == "NOT_MEASURED":
        _refuse("metadata-only validation cannot authorize tensor reads")
    if disk_name(header["schema"]) != SCHEMA or not header["finalized"]:
        _refuse(f"{role} requires a validated finalized model")


_FINALIZED_POLES_CACHE: dict[tuple[str, str], np.ndarray] = {}
_FINALIZED_POLES_CACHE_MAX = 64
_TANGENTIAL_CACHE_HOOK_REGISTERED = False


def _clear_tangential_digests_cache(*, include_finalized: bool = False) -> None:
    """Clear in-flight write digests at stage boundaries; keep bounded generation-keyed finalized digests."""
    _INFLIGHT_DIGEST_BATCHES.clear()
    if include_finalized:
        _FINALIZED_DIGESTS.clear()


def _maybe_register_tangential_cache_hook() -> None:
    global _TANGENTIAL_CACHE_HOOK_REGISTERED
    if _TANGENTIAL_CACHE_HOOK_REGISTERED:
        return
    rt = sys.modules.get("runtime")
    if rt is not None and hasattr(rt, "register_stage_cache_hook"):
        try:
            rt.register_stage_cache_hook(
                "file_io.tangential_store_poles_cache",
                _FINALIZED_POLES_CACHE.clear,
            )
            rt.register_stage_cache_hook(
                "file_io.tangential_store_digests_cache",
                _clear_tangential_digests_cache,
            )
            _TANGENTIAL_CACHE_HOOK_REGISTERED = True
        except (RuntimeError, TypeError, ValueError):
            pass


_maybe_register_tangential_cache_hook()


def _poles_cache_key(source, header) -> tuple[str, str] | None:
    """Stable rank-identical host-only cache key for finalized file-backed ``poles2_ry2``."""
    if not header or not header.get("finalized"):
        return None
    digest = header.get("digest")
    if not isinstance(digest, str) or not digest:
        return None
    if isinstance(source, ResidentSectorModel):
        return None
    raw_path = getattr(source, "path", None) if not isinstance(source, (str, os.PathLike)) else source
    if raw_path is None:
        return None
    try:
        norm_path = os.path.normpath(os.fspath(raw_path))
    except (OSError, TypeError, ValueError):
        return None
    return (norm_path, digest)


def _cached_poles_host(source, header) -> np.ndarray | None:
    if isinstance(source, ResidentSectorModel):
        if not header or not header.get("finalized"):
            return None
        digest = header.get("digest")
        if not isinstance(digest, str) or not digest:
            return None
        cached = getattr(source, "_cached_poles_host", None)
        if cached is not None and getattr(source, "_cached_poles_digest", None) == digest:
            return cached
        return None
    key = _poles_cache_key(source, header)
    return None if key is None else _FINALIZED_POLES_CACHE.get(key)


def _agreed_cached_poles_host(source, header) -> np.ndarray | None:
    """Return cached host poles only when every process agrees on a cache hit."""
    cached = _cached_poles_host(source, header)
    if int(jax.process_count()) <= 1:
        return cached
    from common.collectives import all_gather_processes
    hits = np.asarray(
        all_gather_processes(np.asarray(1 if cached is not None else 0, dtype=np.int32)),
        dtype=np.int32,
    )
    return cached if bool(np.all(hits == 1)) else None


def _store_cached_poles_host(source, header, poles_h: np.ndarray) -> None:
    if not header or not header.get("finalized"):
        return
    digest = header.get("digest")
    if not isinstance(digest, str) or not digest:
        return
    arr = np.array(poles_h, dtype=np.float64, copy=True, order="C")
    arr.setflags(write=False)
    if isinstance(source, ResidentSectorModel):
        source._cached_poles_digest = digest
        source._cached_poles_host = arr
        return
    key = _poles_cache_key(source, header)
    if key is None:
        return
    _maybe_register_tangential_cache_hook()
    if len(_FINALIZED_POLES_CACHE) >= _FINALIZED_POLES_CACHE_MAX and key not in _FINALIZED_POLES_CACHE:
        _FINALIZED_POLES_CACHE.pop(next(iter(_FINALIZED_POLES_CACHE)))
    _FINALIZED_POLES_CACHE[key] = arr


def read_tangential_poles_host(path, *, header, capacity=None) -> tuple[np.ndarray, np.ndarray]:
    """Read immutable ``(poles2_ry2, counts)`` on host ONCE without opening ``SlabIO``.

    Populates the digest-keyed host cache (or the ``ResidentSectorModel`` instance
    slot) so subsequent ``read_tangential_census`` and ``read_tangential_faces``
    calls reuse the exact same ``poles2_ry2`` without re-reading HDF5 or opening
    redundant ``SlabIO`` handles. File-backed lookups occur inside the rank-0
    reader so ranks can never diverge on collective ``rank0_read_payload``.
    """
    _require_finalized_model_header(header, "pole census")
    counts_h = np.asarray(header["K"], dtype=np.int64)
    if not header["Kmax"]:
        return np.ones((header["n_q_irr"], 0), dtype=np.float64), counts_h
    if isinstance(path, ResidentSectorModel):
        cached = _agreed_cached_poles_host(path, header)
        if cached is not None:
            return cached, counts_h
        _check_io_capacity(capacity, path.mesh, header)
        poles_h = _live_poles_host(_read_poles_host(path), counts_h)
        _store_cached_poles_host(path, header, poles_h)
        return poles_h, counts_h

    def _read_rank0():
        cached_r0 = _cached_poles_host(path, header)
        if cached_r0 is not None:
            return cached_r0
        with open_h5_settled(path, "r") as f:
            return np.asarray(f["poles2_ry2"][:], dtype=np.float64)

    poles_raw = rank0_read_payload(path, stage="tangential_model/poles2_ry2", read=_read_rank0)
    poles_h = _live_poles_host(np.asarray(poles_raw, dtype=np.float64), counts_h)
    _store_cached_poles_host(path, header, poles_h)
    return poles_h, counts_h


def read_tangential_census(io, *, header, capacity=None):
    """Return replicated float64 poles² [Nq,Kmax] and int64 counts [Nq].

    This O(Nq*Kmax) metadata is the window planner's census, not factor data.
    Counts mask every padded prefix; the sentinel is never a physical pole.
    capacity is the current map ledger with explicitly bound live_stages.
    """
    _require_finalized_model_header(header, "pole census")
    _check_io_capacity(capacity, io.mesh, header)
    amount = 8 * header["n_q_irr"] * header["Kmax"]
    _admit(capacity, "read_census", amount + 8 * header["n_q_irr"], 2 * amount,
           device_panel=amount, native_host=True, io=io)
    rep = NamedSharding(io.mesh, P())
    counts_h = np.asarray(header["K"], dtype=np.int64)
    if not header["Kmax"]:
        poles_h = np.ones((header["n_q_irr"], 0), dtype=np.float64)
    else:
        cached = _agreed_cached_poles_host(io, header)
        if cached is not None:
            poles_h = cached
        else:
            poles_h = _live_poles_host(_read_poles_host(io), counts_h)
            _store_cached_poles_host(io, header, poles_h)
    counts = device_put_process_local_cached(counts_h, rep)
    return device_put_process_local(poles_h, rep), counts


@lru_cache(maxsize=16)
def _swap_face_orientation_fn(mesh, src_axis: str):
    """Cached device orientation swap ``P(None, src, None, other) -> P(None, other, None, src)``.

    On square meshes (``px == py``), executes ONE 1-hop ``to_transpose_partner``
    ppermute (1/P bytes, zero disk read, zero ``pack_axis``). On rectangular
    meshes (``px != py``), executes a single cached XLA reshard.
    """
    other = "y" if src_axis == "x" else "x"
    in_spec = P(None, src_axis, None, other)
    out_spec = P(None, other, None, src_axis)
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    if px == py:
        if px == 1:
            def _copy_1x1(x):
                from lxkit import device_copy
                mk = None if isinstance(x, jax.core.Tracer) else x.sharding.memory_kind
                out_sh = (
                    NamedSharding(mesh, out_spec)
                    if mk is None
                    else NamedSharding(mesh, out_spec, memory_kind=mk)
                )
                return device_copy(x, sharding=out_sh)

            return _copy_1x1
        from common.collectives import to_transpose_partner
        from jax import shard_map

        def _swap_sq(x):
            return to_transpose_partner(x, px)

        return jax.jit(
            shard_map(
                _swap_sq,
                mesh=mesh,
                in_specs=in_spec,
                out_specs=out_spec,
                check_vma=False,
            )
        )

    def _reshard_rect(x):
        return x

    return jax.jit(_reshard_rect, out_shardings=NamedSharding(mesh, out_spec))


@jax.jit
def _squeeze_component0(b):
    """Drop singleton component axis 2 from a packed scalar factor ``(b, mu, 1, K)``."""
    return b[:, :, 0, :]


def read_tangential_matrix(io, q_span, *, meta, header):
    """Read b[mu_X,K_Y] for bounded matrix evaluation, in packed order.

    Returns complex128 [q,mu,Kp], float64 poles² [q,Kp] and int64 K [q].
    Unlike the two endpoint faces used by Sigma, this matrix remains on all
    processors even for one Gamma parent. Only scalar pole tables replicate.
    """
    if header.get("sector") is not None:
        _refuse("scalar matrix reader cannot consume a sector endpoint; use the face reader")
    _require_finalized_model_header(header, "matrix reader")
    basis, ledger = _check_basis(meta, header), _capacity(meta)
    if io.mesh is not basis.mesh_xy:
        _refuse("reader mesh differs from packed basis mesh")
    _check_io_capacity(ledger, io.mesh, header)
    lo, hi = _span(q_span, header["n_q_irr"], "q_span")
    spec = P(None, "x", None, "y")
    rep = NamedSharding(io.mesh, P())
    if header["Kmax"] == 0:
        _admit(ledger, "empty_matrix", 8 * (hi - lo))
        return (_zeros(io.mesh, P(None, "x", "y"), (hi - lo, basis.n_packed, 0)),
                device_put_process_local_cached(np.ones((hi - lo, 0), np.float64), rep),
                device_put_process_local_cached(np.zeros(hi - lo, np.int64), rep))
    width = padded_axis(header["Kmax"], io.mesh, name="tangential_K",
                        specs=((spec, 3),)).carrier
    shape = (hi - lo, basis.n_canonical, 1, width)
    arg, output, temporary = _conversion_bytes(basis, shape, spec, unpack=False)
    scalar = 32 * (hi - lo) * width
    _admit(ledger, "read_matrix", output + scalar, arg + temporary + output,
           device_panel=max(arg, scalar), native_host=True, io=io)
    b = io.read_slab("factor", shape=shape, offset=(lo, 0, 0, 0),
                     valid_shape=(hi - lo, basis.n_logical, 1, header["Kmax"]),
                     partition_spec=spec)
    b = basis.pack_axis(b, 1, spec=spec)
    counts = np.asarray(header["K"][lo:hi], np.int64)
    poles_h = _read_poles_host(io, shape=(hi - lo, width), offset=(lo, 0))
    poles_d = device_put_process_local(_live_poles_host(poles_h, counts), rep)
    return _squeeze_component0(b), poles_d, counts


def face_width(mesh, kmax, column_span=None):
    """The pole-column carrier ``read_tangential_faces`` returns for one read.

    A whole-K read is the model's Kmax, which an SC run holds fixed
    (``_k_extent``), so every face consumer keyed by this width is compiled
    once.  A column panel keeps the width its schedule admitted.  Both face
    orientations tile it.
    """
    k = int(kmax) if column_span is None else int(column_span[1]) - int(column_span[0])
    return padded_axis(k, mesh, name="tangential_face_K",
                       specs=((P(None,"x",None,"y"),3),(P(None,"y",None,"x"),3))).carrier


def read_tangential_faces(io, q_span, *, meta, header, column_span=None, basis=None,
                           orientations=("x", "y")):
    """Read canonical row faces and pack once at the I/O boundary.

    Returns b_X, b_Y, poles2, K with shapes (b,mu_p,spin,Kcap),
    (b,mu_p,spin,Kcap), (b,Kcap), (b,). Faces use P(None,'x',None,'y')
    and P(None,'y',None,'x'); poles and int64 counts are replicated. K is
    the active count *within the returned column slice*, so every consumer
    can mask with arange(Kcap)<K even when column_span starts above zero.
    ``orientations`` may select one face when an ordered endpoint consumer
    needs only that orientation. The unrequested tuple slot is ``None``;
    the default preserves the original two-face contract.
    """
    orientations = tuple(orientations)
    if not orientations or len(set(orientations)) != len(orientations) or any(
            axis not in ("x", "y") for axis in orientations):
        _refuse(f"face orientations must be a nonempty subset of ('x','y'); got {orientations}")
    _require_finalized_model_header(header, "face reader")
    basis = _check_basis(meta, header, basis)
    components = header.get("factor_components", 1)
    ledger = _capacity(meta)
    if io.mesh is not basis.mesh_xy:
        _refuse("reader mesh differs from packed basis mesh")
    _check_io_capacity(ledger,io.mesh,header)
    lo, hi = _span(q_span, header["n_q_irr"], "q_span")
    if header["Kmax"] == 0 and column_span is None:
        _admit(ledger,"empty_faces",8*(hi-lo))
        shape = (hi-lo,basis.n_packed,components,0)
        faces = {axis: _zeros(io.mesh, P(None,axis,None,"y" if axis == "x" else "x"), shape)
                 for axis in orientations}
        rep = NamedSharding(io.mesh, P())
        return (faces.get("x"), faces.get("y"),
                device_put_process_local_cached(np.ones((hi-lo,0),np.float64), rep),
                device_put_process_local_cached(np.zeros(hi-lo,np.int64), rep))
    c0, c1 = _span(column_span or (0,header["Kmax"]), header["Kmax"], "column_span")
    # Selected orientations share one padded pole extent; counts exclude padding.
    width = face_width(io.mesh, header["Kmax"], None if column_span is None else (c0, c1))
    totals = {}
    for axis in orientations:
        shape = (hi-lo,basis.n_canonical,components,width)
        totals[axis] = _conversion_bytes(
            basis,shape,P(None,axis,None,"y" if axis == "x" else "x"),unpack=False)
    metadata = 32*(hi-lo)*width+8*(hi-lo)
    raw0, packed0, temporary0 = totals[orientations[0]]
    resident = sum(totals[axis][1] for axis in orientations)
    peak = max(raw0 + packed0 + temporary0, 2 * packed0, resident)
    if len(orientations) > 1:
        packed1 = totals[orientations[1]][1]
        peak = max(peak, packed0 + 2 * packed1)
    _admit(ledger,"read_faces",resident+metadata,max(0,peak-resident),
           device_panel=max(raw0, 8*(hi-lo)*width),native_host=True,io=io)
    counts = np.clip(np.asarray(header["K"][lo:hi])-c0,0,c1-c0).astype(np.int64)
    rep = NamedSharding(io.mesh, P())
    counts_d = device_put_process_local_cached(counts, rep)
    # Read factor and pack_axis ONCE for orientations[0]; derive the second
    # orientation directly on device via 1-hop to_transpose_partner swap (50% I/O cut).
    axis0 = orientations[0]
    spec0 = P(None, axis0, None, "y" if axis0 == "x" else "x")
    b = io.read_slab("factor", shape=(hi-lo,basis.n_canonical,components,width),
                     offset=(lo,0,0,c0), valid_shape=(hi-lo,basis.n_logical,components,c1-c0),
                     partition_spec=spec0)
    # Mask once on axis0 (donated in-place) before 1-hop orientation swap.
    faces = {axis0: _live_face(basis.pack_axis(b, 1, spec=spec0), counts_d, basis.active_mask)}
    del b
    if len(orientations) > 1:
        axis1 = orientations[1]
        faces[axis1] = _swap_face_orientation_fn(io.mesh, axis0)(faces[axis0])
    cached_poles = _agreed_cached_poles_host(io, header)
    if cached_poles is not None and cached_poles.shape == (header["n_q_irr"], header["Kmax"]):
        poles_h = np.ones((hi - lo, width), dtype=np.float64)
        if c1 > c0:
            poles_h[:, : c1 - c0] = cached_poles[lo:hi, c0:c1]
    else:
        poles_h = _read_poles_host(io, shape=(hi-lo,width), offset=(lo,c0), valid_shape=(hi-lo,c1-c0))
    poles_d = device_put_process_local(_live_poles_host(poles_h, counts), rep)
    return (faces.get("x"), faces.get("y"), poles_d, counts_d)


@partial(jax.jit, donate_argnums=(0,))
def _live_face(b, counts, mask):
    """Zero a face's pad centroid slots and its columns past each parent's count."""
    live = (jnp.arange(b.shape[-1]) < counts[:, None])[:, None, None, :] & mask[None, :, None, None]
    return jnp.where(live, b, 0.0)


@jax.jit
def _live_poles(poles, counts):
    """Pole columns past each parent's count hold the sentinel 1."""
    return jnp.where(jnp.arange(poles.shape[-1])[None, :] < counts[:, None], poles, 1.0)


# Scratch bank uses the same identity and metadata transactions.
_BANK_SAMPLE_FIELDS = ("Wc", "dWc_ds")
_BANK_MOMENT_FIELDS = ("M1", "M3")
# An ordered bank also carries the time-reversal-odd z-moments the constructor
# reads: M0 at 1/z and M2 at 1/z^3, with M_k = C_(k+1)/2 for the coefficient
# C_(k+1) of Wc at 1/z^(k+1) (the convention that already gives S_m = 2 M_(2m+1)).
_BANK_ODD_MOMENT_FIELDS = ("M0", "M2")

# Retired bank schemas, refused by name: v1 stored W_q(-conj z) at every
# sample, v2 at the fitted line samples, both dense beside a dense W and dW/ds.
_RETIRED_BANK_SCHEMAS = ("lorrax.shared-real-pole-bank.v1", "lorrax.shared-real-pole-bank.v2")


def line_panel_span(plan):
    """Sample ids [p0, p1) stored as direction panels: the fitted samples with Re z != 0.

    At such a line support the constructor reads only the directions Q selected
    from W(z) itself and the actions of W, dW and (ordered) the minus-q partner
    W_q(-conj z) on Q and on O = W Q (``gw.tangential_directions``), so the
    producer stores those and no dense matrix. A fitted sample on the imaginary
    axis (-conj z = z; its ordered conjugate direction needs O outside span(Q))
    and every held sample stay dense. The recipe lists the fitted line supports
    first, so the span is contiguous (refused otherwise).
    """
    z = {int(d): complex(v) for d, v in zip(plan["distinct_id"], plan["z_ry"])}
    ids = sorted(int(s) for s in plan["fit_ids"] if z[int(s)].real != 0)
    if not ids:
        return (0, 0)
    if ids != list(range(ids[0], ids[-1] + 1)):
        _refuse("line-panel samples are not one contiguous sample span")
    return (ids[0], ids[-1] + 1)


def _panel_span(header):
    return tuple(int(v) for v in header["line_panels"]["sample_span"])


def _has_line_panels(header):
    p0, p1 = _panel_span(header)
    return p1 > p0


def dense_sample_rows(header, ids):
    """Rows of the dense Wc/dWc_ds sample axis for sample ids outside the panel span.

    The dense axis holds every sample except the line-panel span [p0, p1):
    row = id below p0, id - (p1 - p0) above it. A line-panel id refuses by name.
    """
    p0, p1 = _panel_span(header)
    nsample = int(header["bank_shape"]["nsample"])
    rows = []
    for sid in ids:
        sid = int(sid)
        if not 0 <= sid < nsample:
            _refuse(f"sample id {sid} outside the bank's {nsample} samples")
        if p0 <= sid < p1:
            _refuse(f"sample {sid} is a line-panel sample: its dense W is not stored, "
                    "only its directions and their actions (read_line_panels)")
        rows.append(sid if sid < p0 else sid - (p1 - p0))
    return rows


def _dense_sample_count(header):
    p0, p1 = _panel_span(header)
    return int(header["bank_shape"]["nsample"]) - (p1 - p0)


def _bank_sample_fields(header):
    """Every dense dataset with a sample axis."""
    return _BANK_SAMPLE_FIELDS


def _sample_field(header, name):
    """(mask key, mask column, dense sample rows) of a dense sample-axis field, else None."""
    if name in _BANK_SAMPLE_FIELDS:
        return "sample_written", _BANK_SAMPLE_FIELDS.index(name), _dense_sample_count(header)
    return None


def line_panel_name(family, sample, cross=False):
    """Dataset of one line sample's panels for one endpoint family."""
    return f"line_{family}_{int(sample):03d}" + ("_cross" if cross else "")


def _bank_masks(header):
    """Mask key -> bool array of every committed-field mask the bank carries."""
    keys = ("sample_written", "moment_written") + (
        ("line_written",) if _has_line_panels(header) else ())
    return {key: np.asarray(header[key], dtype=bool) for key in keys}


def _bank_is_complete(header, masks=None):
    """Whether every required field of a scratch bank is committed."""
    masks = _bank_masks(header) if masks is None else masks
    if header.get("held_samples_omitted"):
        held_ids = [int(i) for i in header["bank_sample_plan"]["held_ids"]]
        held_rows = dense_sample_rows(header, held_ids)
        samples = masks["sample_written"]
        fit_mask = np.ones(samples.shape[1], dtype=bool)
        if held_rows:
            fit_mask[held_rows] = False
        return bool(
            samples[:, fit_mask, :].all()
            and all(bool(m.all()) for k, m in masks.items() if k != "sample_written")
        )
    return all(bool(mask.all()) for mask in masks.values())


def _bank_moment_fields(header):
    """Moment datasets of one bank: M1/M3, plus M0/M2 when it carries odd moments."""
    return (_BANK_MOMENT_FIELDS + (_BANK_ODD_MOMENT_FIELDS if header.get("odd_moments") else ())
            + (("constant",) if "photon_layout" in header else ()))


class ResidentBankPayload(CollectiveIOGuard):
    """One map's construction scratch held on the devices instead of a file.

    The bank is produced frequency-major (one Green/FFT stream per sample for
    every parent) and consumed parent-major by the constructor, so the file
    route writes and then re-reads the whole payload once. When that payload
    fits (``gw.tangential_screening._bank_residence``) it stays here: each field is the
    canonical-order array the file would hold, ``[nq, nsample, d_c, d_c]`` or
    ``[nq, d_c, d_c]`` complex128 at ``P(None,[None,],'x','y')`` with exact
    zeros past the logical extent, i.e. ``16 * payload / P`` bytes per rank.
    A line-panel dataset (``line_panel_name``) is the rectangular
    ``[nq, fields, rows, width]`` array the file holds, stored at its own shape.

    It implements only the dataset subset of the ``SlabIO`` handle that the
    bank writer and reader use (``create_dataset``, ``write_slab``,
    ``read_slab``, ``sync_writes``, ``write_attr``), so the header, masks,
    identity checks, admissions and canonical packing are the file route's
    own code. The header is kept as the JSON text the file would store.
    Reads return exactly the file read's values: one sliced face copy, moved
    to batch layout by the same staged exchange as a permuted file read.

    ``memory_kind="host"`` and ``"file"`` are the tiers for a payload the
    devices cannot hold: every field is SlabIO's per-rank streamed store
    (``file_io.slab_io.StreamedBank``) in host memory or in one file per
    rank, a record per (lead index, q) tile, q-major within a lead index, so
    a q span of one sample is one contiguous run. A write returns once its
    tiles are queued (they leave the device in pinned pieces behind it); the
    first read of a field waits for its writes. ``fits`` is False on every
    rank when a file store made at initialization cannot reserve its bytes; a
    field created later (line panels, contact fields) that the filesystem
    refuses is held in host memory instead. The devices hold only the span
    being read.
    """

    def __init__(self, mesh, *, carrier, label, memory_kind="device", root=None):
        if memory_kind not in ("device", "host", "file"):
            _refuse(f"resident bank memory kind {memory_kind!r}")
        self.mesh = mesh
        self.carrier = int(carrier)
        self.label = str(label)
        self.memory_kind = memory_kind
        self.root = root
        self.header_json = None
        self.fits = True
        self._late_host = False
        self._fields = {}
        self._logical = {}
        self._stored = {}
        self._packed_fields = set()
        self._pending = set()
        self._depth, self._read = 0, False
        self._init_io_guard(
            io_path=str(root),
            io_stage_prefix="resident_bank",
            collective_close=(memory_kind != "device"),
        )
        # name -> replicated device bool: every ``require_finite`` write of the
        # field was all-finite.  Read ONCE, when the masks publish (write_attr).
        self._finite = {}

    def __str__(self):
        tier = {"device": "device-resident", "host": "host-resident",
                "file": "per-rank file"}[self.memory_kind]
        return f"{tier} tangential bank ({self.label})"

    def __enter__(self):
        self._depth += 1
        return self

    def _drain_io_workers(self) -> None:
        if self.memory_kind == "device":
            self._pending.clear()
            return
        # Drain in-flight worker futures WITHOUT clearing ``self._pending`` so
        # exiting ``with bank:`` before ``sync_writes()`` does not skip
        # ``store.commit()`` / ``flush_eviction()`` on a subsequent ``read_slab()``.
        for name in sorted(self._pending):
            store = self._fields.get(name)
            if store is None:
                continue
            if hasattr(store, "_drain_io_workers"):
                try:
                    store._drain_io_workers()
                except BaseException as exc:  # noqa: BLE001
                    self.record_io_error(exc)
            if hasattr(store, "current_io_error"):
                err_i = store.current_io_error()
                if err_i is not None:
                    self.record_io_error(err_i)

    def _collect_store_errors(self) -> tuple[BaseException | None, list[tuple[object, BaseException]]]:
        store_err: BaseException | None = None
        agreed_stores: list[tuple[object, BaseException]] = []
        for store in self._fields.values():
            if hasattr(store, "check_reads"):
                err_i = store.check_reads()
                if store_err is None and err_i is not None:
                    store_err = err_i
            if hasattr(store, "current_io_error"):
                err_w = store.current_io_error()
                if err_w is not None:
                    agreed_stores.append((store, err_w))
                    if store_err is None:
                        store_err = err_w
        return store_err, agreed_stores

    def __exit__(self, exc_type, exc, tb):
        # Tier reads and pending writes inside a ``with`` are drained, checked,
        # and agreed unconditionally on non-device banks once per outermost
        # context exit (never gated on rank-local ``self._read`` so an exception
        # on one rank before its first read cannot leave peer ranks blocked).
        self._depth -= 1
        if not self._depth:
            self._drain_io_workers()
            self._agree_reads(context_error=exc)
        return False

    def _agree_reads(self, *, context_error: BaseException | None = None):
        self._read = False
        if self.memory_kind == "device":
            return
        store_err, agreed_stores = self._collect_store_errors()
        try:
            self.agree_io("read", context_error=context_error, extra_error=store_err)
        finally:
            for store, err_w in agreed_stores:
                if callable(getattr(store, "clear_io_error", None)):
                    store.clear_io_error(err_w)

    def payload_bytes_per_rank(self):
        return sum(_local_bytes(shape, np.complex128, self.mesh, self._spec(len(shape)))
                   for shape in self._stored.values())

    def release_slab(self, q_span) -> int:
        """Progressively release consumed ``q_span = (q0, q1)`` host-mmap pages (MADV_DONTNEED)."""
        if self.memory_kind != "host":
            return 0
        q0, q1 = int(q_span[0]), int(q_span[1])
        if q1 <= q0:
            return 0
        freed = 0
        for name, store in self._fields.items():
            stored = self._stored.get(name)
            if stored is None or not hasattr(store, "release_slab"):
                continue
            nq = int(stored[0])
            lo, hi = max(0, q0), min(nq, q1)
            if hi <= lo:
                continue
            n_leads = int(stored[1]) if len(stored) == 4 else 1
            runs = [(lead * nq + lo, lead * nq + hi) for lead in range(n_leads)]
            freed += int(store.release_slab(runs=runs))
        return freed

    def release(self):
        """Drop every payload (the streamed stores on every rank); the handle cannot be read afterwards."""
        first_err: BaseException | None = None
        if self.memory_kind != "device":
            for store in self._fields.values():
                try:
                    store.release()
                except BaseException as exc:  # noqa: BLE001
                    if first_err is None:
                        first_err = exc
        self._pending.clear()
        self._fields.clear()
        self._packed_fields.clear()
        self._finite.clear()
        self.header_json = None
        if first_err is not None:
            raise first_err

    def _spec(self, ndim):
        return P(*((None,) * (ndim - 2)), "x", "y")

    def _lead(self, offset):
        # Rank-identical host offsets, placed once per distinct value.
        return device_put_process_local_cached(
            np.asarray(offset[:-2], np.int32), NamedSharding(self.mesh, P()))

    def create_dataset(self, name, *, shape, dtype):
        shape = tuple(int(s) for s in shape)
        if np.dtype(dtype) != np.dtype(np.complex128) or len(shape) not in (3, 4):
            _refuse(f"resident bank {name} must be complex128 [nq,(nsample,),d,d]")
        if name in self._fields:
            if self._logical[name] != shape:
                _refuse(f"resident bank {name} extent changed")
            return
        if name.startswith("line_"):
            # Direction panels are stored at their own rectangular shape.
            stored = shape
        elif max(shape[-2:]) > self.carrier:
            _refuse(f"resident bank {name} logical extent exceeds canonical carrier")
        else:
            stored = shape[:-2] + (self.carrier, self.carrier)
        # Host and file tiers: SlabIO's per-rank streamed store, one record per
        # (lead index, q) tile, q-major within each lead index so a q span of
        # one sample is one contiguous run; an unwritten tile reads as zeros.
        store = (_resident_zeros(self.mesh, stored)
                 if self.memory_kind == "device" else self._tier_store(name, stored, self.memory_kind))
        if self.memory_kind != "device" and not store.fits:
            if self.header_json is None:
                # At initialization: the caller takes the shared scratch file.
                self.fits = False
            elif self.memory_kind == "file":
                # A field created after initialization (a line panel, a contact
                # field) has no file route left to change: fall back to host RAM
                # ONLY when agreed host headroom can hold it, else refuse cleanly
                # with GATE streamed_bank_capacity instead of silently OOM-killing.
                from common.host_spill import effective_host_bytes_per_process

                store.release()
                n_loc_devs = max(1, len(self.mesh.local_devices))
                need_per_proc = int(_local_bytes(stored, np.complex128, self.mesh, self._spec(len(stored)))) * n_loc_devs
                avail_per_proc = float(effective_host_bytes_per_process(0.9))
                if need_per_proc > avail_per_proc:
                    raise RuntimeError(
                        f"GATE streamed_bank_capacity: late dataset {name!r} "
                        f"({need_per_proc / (1 << 20):.1f} MiB/process) failed file-tier capacity "
                        f"on {self.root!r} and does not fit in host RAM; "
                        f"got: need={need_per_proc} B, avail={max(0, int(avail_per_proc))} B; "
                        f"want: need <= avail; why: silent host fallback would OOM-kill the node; "
                        f"fix: free scratch space, increase node count P, or reduce tangential line panels."
                    )
                store = self._tier_store(name, stored, "host")
                if not store.fits:
                    refused = getattr(store, "_refused", "host store creation failed")
                    store.release()
                    raise RuntimeError(
                        f"GATE streamed_bank_capacity: late dataset {name!r} host fallback failed; "
                        f"got: {refused}; want: store.fits == True; "
                        f"why: cannot allocate host fallback bank; "
                        f"fix: free host RAM or scratch space, or increase node count P."
                    )
                if jax.process_index() == 0 and not self._late_host:
                    # A RuntimeWarning, so the production report's WARNINGS block keeps it.
                    import warnings
                    warnings.warn(f"{self}: {name} and any later field the filesystem refuses "
                                  "(capacity) are held in host memory", RuntimeWarning, stacklevel=2)
                self._late_host = True
            else:
                refused = getattr(store, "_refused", "store creation failed")
                store.release()
                raise RuntimeError(
                    f"GATE streamed_bank_capacity: late dataset {name!r} failed on tier "
                    f"{self.memory_kind!r}; got: {refused}; want: store.fits == True; "
                    f"why: late dataset allocation refused on {self.memory_kind!r} tier; "
                    f"fix: increase host RAM / node count P or reduce tangential line panels."
                )
        self._fields[name] = store
        self._logical[name] = shape
        self._stored[name] = stored

    def _tier_store(self, name, stored, kind):
        from file_io.slab_io import StreamedBank
        px, py = int(self.mesh.shape["x"]), int(self.mesh.shape["y"])
        if stored[-2] % px or stored[-1] % py:
            _refuse(f"resident bank {name} face {stored[-2:]} is not mesh-divisible")
        r, c = stored[-2] // px, stored[-1] // py
        return StreamedBank(self.mesh, root=self.root, label=f"bank_{name}", kind=kind,
                            n_out=int(np.prod(stored[:-2])), q=1,
                            segments=((r, c, ((0, 0, 0, 0, r, c),)),), tile=(r, c),
                            unwritten_zero=True)

    def write_attr(self, name, value):
        # Masks and typed tables are authenticated by the JSON header alone.
        if name == "header_json":
            # The header carries the masks: no span of a non-finite write
            # publishes (the deferred check of ``write_slab(require_finite)``).
            self._refuse_nonfinite_writes()
            self.header_json = bytes(value).decode()

    def _refuse_nonfinite_writes(self):
        """The deferred finite check: ONE device read for every checked write.

        A resident write has no host copy to scan (the file route checks the
        writer's staging bytes), so each ``require_finite`` write ANDs a device
        reduction into its field's flag without a sync; the flags are read here,
        together, where the masks publish.  The flags are global reductions, so
        every rank reads the same verdict and refuses identically.
        """
        if not self._finite:
            return
        names = sorted(self._finite)
        per_field = [self._finite[n] for n in names]
        flat = [flag for flags in per_field for flag in flags]
        self._finite.clear()
        vals = [bool(v) for v in jax.device_get(flat)]
        bad, pos = [], 0
        for name, flags in zip(names, per_field):
            if not all(vals[pos:pos + len(flags)]):
                bad.append(name)
            pos += len(flags)
        if bad:
            _refuse(f"scratch {bad[0]} contains nonfinite values "
                    f"(resident bank {self.label}; fields {bad})")

    def sync_writes(self):
        if self.memory_kind == "device":
            return None
        pending_names = sorted(self._pending)
        self._pending.clear()
        agreed_stores: list[tuple[object, BaseException]] = []
        first_err: BaseException | None = None
        for name in pending_names:
            store = self._fields.get(name)
            if store is None:
                continue
            try:
                if hasattr(store, "_drain_io_workers"):
                    store._drain_io_workers()
                    for sub in getattr(store, "stores", {}).values():
                        if hasattr(sub, "flush_eviction"):
                            sub.flush_eviction()
                elif hasattr(store, "commit"):
                    store.commit()
            except BaseException as exc:  # noqa: BLE001
                self.record_io_error(exc)
                if first_err is None:
                    first_err = exc
            if hasattr(store, "current_io_error"):
                err_i = store.current_io_error()
                if err_i is not None:
                    self.record_io_error(err_i)
                    agreed_stores.append((store, err_i))
                    if first_err is None:
                        first_err = err_i
        for store in self._fields.values():
            if hasattr(store, "current_io_error"):
                err_i = store.current_io_error()
                if err_i is not None:
                    self.record_io_error(err_i)
                    agreed_stores.append((store, err_i))
                    if first_err is None:
                        first_err = err_i
        try:
            self.agree_io("sync_writes", extra_error=first_err)
        finally:
            for store, err_i in agreed_stores:
                if callable(getattr(store, "clear_io_error", None)):
                    store.clear_io_error(err_i)
        return None

    def write_slab(self, name, A, *, offset, require_finite=False, active_mask=None):
        """``require_finite``: the check is deferred to the mask publish
        (:meth:`_refuse_nonfinite_writes`), never a per-write sync."""
        if name not in self._fields:
            _refuse(f"resident bank {name} was not created")
        store, stored = self._fields[name], self._stored[name]
        offset = tuple(int(v) for v in offset)
        if (A.ndim != len(stored) or tuple(A.shape[-2:]) != stored[-2:]
                or any(o != 0 for o in offset[-2:])
                or any(o + s > n for o, s, n in zip(offset, A.shape, stored))
                or not A.sharding.is_equivalent_to(NamedSharding(self.mesh, self._spec(A.ndim)), A.ndim)):
            _refuse(f"resident bank {name} write must be a face-tiled full-carrier span")
        is_line = name.startswith("line_")
        rep = NamedSharding(self.mesh, P())
        if is_line:
            row_m = (np.asarray(active_mask, dtype=bool)
                     if active_mask is not None else np.ones(stored[-2], dtype=bool))
            col_m = np.ones(stored[-1], dtype=bool)
            need_mask = active_mask is not None and not bool(row_m.all())
        else:
            if active_mask is not None:
                row_m = col_m = np.asarray(active_mask, dtype=bool)
            else:
                lim = self._logical[name][-1]
                row_m = col_m = np.arange(stored[-1]) < lim
            need_mask = not bool(row_m.all())
        if self.memory_kind == "device":
            row_d = device_put_process_local_cached(row_m, rep)
            col_d = device_put_process_local_cached(col_m, rep)
            chk = device_put_process_local_cached(np.bool_(bool(require_finite)), rep)
            updated, ok = _resident_update(self.mesh, len(stored))(
                store, A, self._lead(offset), row_d, col_d, chk)
            self._fields[name] = updated
            if require_finite:
                self._finite.setdefault(name, []).append(ok)
            return
        if require_finite:
            self._finite.setdefault(name, []).append(_all_finite(self.mesh)(A))
        row_d = device_put_process_local_cached(row_m, rep) if need_mask else None
        col_d = device_put_process_local_cached(col_m, rep) if need_mask else None
        nq, q0, span = stored[0], offset[0], A.shape[0]
        for k in range(A.shape[1] if A.ndim == 4 else 1):
            lead = offset[1] + k if A.ndim == 4 else 0
            # Returns at once: the store moves the tiles off the device behind it.
            # Mask per k-slice inside _tier_tiles rather than cloning the full 4D tensor.
            if A.ndim == 4:
                k_d = device_put_process_local_cached(np.int32(k), rep)
                tile = (
                    _tier_tiles(self.mesh, True, True)(A, k_d, row_d, col_d)
                    if need_mask else _tier_tiles(self.mesh, True)(A, k_d)
                )
            else:
                tile = (
                    _tier_tiles(self.mesh, False, True)(A, row_d, col_d)
                    if need_mask else _tier_tiles(self.mesh, False)(A)
                )
            store.put(0, tile, [(i, lead * nq + q0 + i) for i in range(span)])
            del tile
        self._pending.add(name)

    def read_slab_packed(self, name, *, shape, offset, dtype, partition_spec,
                         valid_shape=None, basis=None, pack_kind=None, _agree=True):
        """Read a span and optionally fuse face->batch exchange + local centroid pack."""
        if name not in self._fields:
            _refuse(f"resident bank {name} has no payload")
        store, stored = self._fields[name], self._stored[name]
        shape = tuple(int(s) for s in shape)
        offset = tuple(int(v) for v in offset)
        valid = shape if valid_shape is None else tuple(int(v) for v in valid_shape)
        logical = self._logical[name]
        if (np.dtype(dtype) != np.dtype(np.complex128) or len(shape) != len(stored)
                or shape[-2:] != stored[-2:] or any(o != 0 for o in offset[-2:])
                or any(o < 0 for o in offset)
                or valid[:-2] != shape[:-2] or valid[-2:] != logical[-2:]
                or any(o + s > n for o, s, n in zip(offset, shape, stored))):
            _refuse(f"resident bank {name} read must request full-carrier spans")
        face = self._spec(len(stored))
        layout = _bank_layout(None if tuple(partition_spec) == tuple(face) else partition_spec)
        already_packed = name in self._packed_fields
        eff_pack = (None if (already_packed or basis is None or basis.is_identity)
                    else pack_kind)
        if self.memory_kind == "device":
            full_lead = (tuple(shape[:-2]) == stored[:-2]
                         and all(o == 0 for o in offset[:-2]))
            if layout == "face":
                value = (store if full_lead
                         else _resident_slice(self.mesh, len(stored), shape[:-2])(
                             store, self._lead(offset)))
                if eff_pack == "operator":
                    return basis.pack_operator(value, spec=face)
                if eff_pack == "axis2":
                    return basis.pack_axis(value, 2, spec=face)
                return value
            rep = NamedSharding(self.mesh, P())
            if eff_pack is None:
                common = target = 0
                fwd_d = device_put_process_local_cached(np.zeros((0,), np.int32), rep)
            else:
                common = max(basis.n_canonical, basis.n_packed)
                target = basis.n_packed
                _, fwd = basis._maps(1)
                fwd_d = device_put_process_local_cached(fwd, rep)
            lead_d = (device_put_process_local_cached(np.zeros((len(stored) - 2,), np.int32), rep)
                      if full_lead else self._lead(offset))
            return _resident_batch_read_pack(
                self.mesh, len(stored), shape[:-2], full_lead, eff_pack, common, target
            )(store, lead_d, fwd_d)
        if name in self._pending:
            store.commit()
            self._pending.discard(name)
        nq, q0, span = stored[0], offset[0], shape[0]
        leads = range(offset[1], offset[1] + shape[1]) if len(shape) == 4 else (0,)
        nxt = q0 + span if q0 + 2 * span <= nq else None
        value = _tier_lead(self.mesh, len(shape), len(leads))(store.read_runs(
            [(s * nq + q0, s * nq + q0 + span) for s in leads],
            then=None if nxt is None else ([(s * nq + nxt, s * nq + nxt + span) for s in leads], None)))
        self._read = True
        if _agree:
            try:
                self._agree_reads()
            except BaseException:
                from common.host_spill import safe_delete
                safe_delete(value)
                raise
        value = value if layout == "face" else _to_batch_layout(self.mesh, value)
        if eff_pack == "operator":
            return basis.pack_operator(value, spec=partition_spec)
        if eff_pack == "axis2":
            return basis.pack_axis(value, 2, spec=partition_spec)
        return value

    def read_slab(self, name, *, shape, offset, dtype, partition_spec, valid_shape=None):
        return self.read_slab_packed(
            name, shape=shape, offset=offset, dtype=dtype,
            partition_spec=partition_spec, valid_shape=valid_shape,
            basis=None, pack_kind=None)

    def read_multi(self, requests, *, partition_spec):
        """N :meth:`read_slab` requests: agrees all non-device reads once before returning."""
        if self.memory_kind == "device" or not requests:
            return [self.read_slab(r["name"], shape=r["shape"], offset=r["offset"],
                                   dtype=r["dtype"], partition_spec=partition_spec,
                                   valid_shape=r.get("valid_shape"))
                    for r in requests]
        from common.host_spill import safe_delete

        raw_vals = []
        layouts = []
        try:
            for r in requests:
                face = self._spec(len(r["shape"]))
                layouts.append(_bank_layout(None if tuple(partition_spec) == tuple(face) else partition_spec))
                raw_vals.append(self.read_slab_packed(
                    r["name"], shape=r["shape"], offset=r["offset"],
                    dtype=r["dtype"], partition_spec=face,
                    valid_shape=r.get("valid_shape"), basis=None, pack_kind=None, _agree=False,
                ))
            self._agree_reads()
            out = []
            try:
                for idx, (val, layout) in enumerate(zip(raw_vals, layouts)):
                    raw_vals[idx] = None
                    if layout == "face":
                        out.append(val)
                    else:
                        conv = _to_batch_layout(self.mesh, val)
                        if conv is not val:
                            safe_delete(val)
                        out.append(conv)
                return out
            except BaseException:
                safe_delete(*out)
                raise
        except BaseException:
            safe_delete(*raw_vals)
            raise


@lru_cache(maxsize=None)
def _all_finite(mesh):
    """``all(isfinite(a))`` as a replicated device bool (no host read)."""
    def check_finite(a):
        return jnp.all(jnp.isfinite(a))
    return jax.jit(check_finite, out_shardings=NamedSharding(mesh, P()))


@lru_cache(maxsize=None)
def _tier_tiles(mesh, is_4d, masked: bool = False):
    """A face-tiled field span → its tiles ``[q, 1, R, C]`` for runtime lead index ``k``."""
    spec = NamedSharding(mesh, P(None, None, "x", "y"))
    if not is_4d:
        if not masked:
            @partial(jax.jit, out_shardings=spec)
            def expand_tile(a):
                return a[:, None]
            return expand_tile

        @partial(jax.jit, out_shardings=spec)
        def expand_tile_masked(a, row_mask, col_mask):
            mask = row_mask[:, None] & col_mask[None, :]
            return jnp.where(mask, a[:, None], jnp.asarray(0, dtype=a.dtype))
        return expand_tile_masked

    if not masked:
        @partial(jax.jit, out_shardings=spec)
        def take_tile(a, k):
            return jax.lax.dynamic_slice_in_dim(a, k, 1, axis=1)
        return take_tile

    @partial(jax.jit, out_shardings=spec)
    def take_tile_masked(a, k, row_mask, col_mask):
        sl = jax.lax.dynamic_slice_in_dim(a, k, 1, axis=1)
        mask = row_mask[:, None] & col_mask[None, :]
        return jnp.where(mask, sl, jnp.asarray(0, dtype=a.dtype))
    return take_tile_masked


@lru_cache(maxsize=None)
def _tier_lead(mesh, ndim, n):
    """A tier read ``[n·q, 1, R, C]`` (lead-major runs) → the face span ``[q, (n,), R, C]``."""
    spec = NamedSharding(mesh, P(*((None,) * (ndim - 2)), "x", "y"))
    if ndim == 3:
        def squeeze_lead(run):
            return run[:, 0]
        return jax.jit(squeeze_lead, out_shardings=spec)

    def unflatten_lead(run):
        return jnp.swapaxes(run.reshape((n, -1) + run.shape[2:]), 0, 1)
    return jax.jit(unflatten_lead, out_shardings=spec)


def _resident_zeros(mesh, shape):
    return _zeros(mesh, P(*((None,) * (len(shape) - 2)), "x", "y"), tuple(shape))


@lru_cache(maxsize=None)
def _resident_mask_2d(mesh, ndim):
    """Apply runtime 1D row/col boolean masks on trailing axes (host-tier writes)."""
    spec = NamedSharding(mesh, P(*((None,) * (ndim - 2)), "x", "y"))

    def mask_2d(value, row_mask, col_mask):
        mask = row_mask[:, None] & col_mask[None, :]
        return jnp.where(mask, value, jnp.zeros((), value.dtype))
    return jax.jit(mask_2d, out_shardings=spec)


@lru_cache(maxsize=None)
def _resident_update(mesh, ndim):
    """In-place span update with runtime row/col mask and optional finiteness check."""
    spec = NamedSharding(mesh, P(*((None,) * (ndim - 2)), "x", "y"))
    rep = NamedSharding(mesh, P())

    def update(store, value, lead, row_mask, col_mask, check_finite):
        ok = jax.lax.cond(
            check_finite,
            lambda v: jnp.all(jnp.isfinite(v)),
            lambda _: jnp.asarray(True),
            value,
        )
        mask = row_mask[:, None] & col_mask[None, :]
        value = jnp.where(mask, value, jnp.zeros((), value.dtype))
        zero = jnp.zeros((), lead.dtype)
        start = tuple(lead[i] for i in range(ndim - 2)) + (zero, zero)
        return jax.lax.dynamic_update_slice(store, value, start), ok
    return jax.jit(update, donate_argnums=(0,), out_shardings=(spec, rep))


@lru_cache(maxsize=None)
def _resident_slice(mesh, ndim, lead_shape):
    spec = NamedSharding(mesh, P(*((None,) * (ndim - 2)), "x", "y"))

    def take(store, lead):
        zero = jnp.zeros((), lead.dtype)
        start = tuple(lead[i] for i in range(ndim - 2)) + (zero, zero)
        return jax.lax.dynamic_slice(store, start, tuple(lead_shape) + tuple(store.shape[-2:]))
    return jax.jit(take, out_shardings=spec)


@lru_cache(maxsize=None)
def _resident_batch_read_pack(mesh, ndim, lead_shape, full_lead, pack_kind, common, target):
    """Fused (optional slice) + volume-preserving face->batch + optional local centroid pack."""
    from jax import shard_map
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    p = px * py
    face_spec = P(*((None,) * (ndim - 2)), "x", "y")
    batch_spec = P(("x", "y"), *((None,) * (ndim - 1)))

    def body(tile, lead, fwd):
        if full_lead:
            x = tile
        else:
            zero = jnp.zeros((), lead.dtype)
            start = tuple(lead[i] for i in range(ndim - 2)) + (zero, zero)
            x = jax.lax.dynamic_slice(tile, start, tuple(lead_shape) + tuple(tile.shape[-2:]))
        if p > 1:
            x = lxkit.all_to_all(x, ("x", "y"), split_axis=0, concat_axis=0, tiled=True)
            if ndim == 3:
                b, m, n = x.shape
                x = jnp.transpose(
                    x.reshape(px, py, b // p, m, n), (2, 0, 3, 1, 4)
                ).reshape(b // p, px * m, py * n)
            else:
                b, s, m, n = x.shape
                x = jnp.transpose(
                    x.reshape(px, py, b // p, s, m, n), (2, 3, 0, 4, 1, 5)
                ).reshape(b // p, s, px * m, py * n)

        def _pack_1d(arr, axis):
            if common > int(arr.shape[axis]):
                widths = [(0, 0)] * arr.ndim
                widths[axis] = (0, common - int(arr.shape[axis]))
                arr = jnp.pad(arr, widths)
            arr = jnp.take(arr, fwd, axis=axis)
            if target < common:
                arr = jax.lax.slice_in_dim(arr, 0, target, axis=axis)
            return arr

        if pack_kind == "operator":
            x = _pack_1d(x, ndim - 2)
            x = _pack_1d(x, ndim - 1)
        elif pack_kind == "axis2":
            x = _pack_1d(x, 2)
        return x

    return jax.jit(shard_map(
        body, mesh=mesh, in_specs=(face_spec, P(), P()),
        out_specs=batch_spec, check_vma=False))


def _model_carrier(mesh, kmax):
    """The resident model's pole-column carrier: Kmax padded to both mesh axes."""
    return padded_axis(max(int(kmax), 1), combined_divisor(mesh.shape["x"], mesh.shape["y"]),
                       name="tangential_model_K").carrier


def admit_resident_model(ledger, R, stage, upstream):
    """The one admission of a device-resident model (scalar or sector).

    It stays resident when R and one copy fit in half of the device budget
    beside ``upstream``; R is then reserved as ``stage``. Returns the receipt:
    ``residence`` "device" with ``stage``, or "file" with the reason.
    """
    receipt = dict(residence="file", payload_bytes_per_rank=int(R))
    both = ledger.preview(resident_bytes_per_rank=2 * R, workspace_bytes_per_rank=0,
                          concurrent_with=upstream)
    receipt["half_budget_bytes_per_rank"] = int(both["available_device_bytes_per_rank"]) // 2
    if both["aggregate_bytes_per_rank"] > receipt["half_budget_bytes_per_rank"]:
        receipt["reason"] = "model and one copy exceed half the device budget"
        return receipt
    ledger.reserve(stage, resident_bytes_per_rank=R, workspace_bytes_per_rank=0,
                   concurrent_with=upstream)
    receipt.update(residence="device", stage=stage,
                   reason="model and one copy fit in half the device budget")
    return receipt


class ResidentSectorModel:
    """One tangential model held on the devices instead of a file.

    The constructor writes the model and Sigma reads it in the same map: the
    four sector models of a photon map
    (``gw.tangential_sectors._sector_model_residence``) and the scalar model
    of an SC map (``gw.tangential_screening._scalar_model_residence``), each
    when it fits. ``write_tangential_model`` stages each batch, finalization
    assembles the file's own datasets (``factor`` [nq, nmu, components,
    Kmax], exact zeros past each K; ``poles2_ry2`` [nq, Kmax], 1 past each K)
    on a mesh-divisible carrier, and every reader (census, faces, matrix,
    digest) goes through ``read_slab`` with SlabIO's semantics, so Sigma, the
    head and the static W read the file route's values bit for bit (their
    results are bitwise where the Sigma/W0 panel schedule is unchanged: the
    resident stage narrows that budget by R). Only reads are implemented;
    writes are the staging.
    """

    @staticmethod
    def payload_bytes(mesh, nq, rows, kmax):
        """Per-rank bytes of a finalized model: the factor [nq, rows, K carrier]
        on the XY face plus the replicated poles [nq, K]. ``rows`` is the
        canonical centroid extent times the factor components."""
        return 16*int(nq)*int(rows)*_model_carrier(mesh, kmax)//int(mesh.size) + 8*int(nq)*int(kmax)

    def __init__(self, mesh, *, label):
        self.mesh = mesh
        self.label = str(label)
        self.header_json = None
        self.final_commit = None
        self.staging = {}
        self._fields = {}
        self._logical = {}
        self._cached_poles_host: np.ndarray | None = None
        self._cached_poles_digest: str | None = None

    def __str__(self):
        return f"device-resident tangential model ({self.label})"

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False

    def logical(self, name):
        return self._logical.get(name)

    def release(self):
        """Drop every device payload; the model cannot be read afterwards."""
        self.staging.clear()
        self._fields.clear()
        self.header_json = None
        self._cached_poles_host = None
        self._cached_poles_digest = None

    def finalize_payload(self, header, *, n_canonical):
        """Assemble the file's final datasets from the staged batches."""
        self._cached_poles_host = None
        self._cached_poles_digest = None
        nq, nmu, kmax = header["n_q_irr"], header["n_mu_logical"], header["Kmax"]
        components = header.get("factor_components", 1)
        carrier = _model_carrier(self.mesh, kmax)
        counts = np.asarray(header["K"], np.int64)
        factors, poles = [], []
        for batch in sorted(header["batches"], key=lambda row: row["lo"]):
            canonical, staged, width = self.staging.pop(batch["name"])
            # Batch widths are runtime operands: one executable per staged shape.
            factors.append(_model_factor_block(self.mesh, canonical.shape, carrier, nmu)(
                canonical, np.int32(width)))
            poles.append(_model_pole_block(self.mesh, staged.shape, kmax)(
                staged, counts[batch["lo"]:batch["hi"]]))
        # One batch (the scalar constructor's only write) is already the
        # dataset: no concatenated copy beside it.
        self._fields["factor"] = factors[0] if len(factors) == 1 else _model_concat(self.mesh, 4)(*factors)
        self._fields["poles2_ry2"] = poles[0] if len(poles) == 1 else _model_concat(self.mesh, 2)(*poles)
        del factors, poles
        self._logical["factor"] = (nq, nmu, components, kmax)
        self._logical["poles2_ry2"] = (nq, kmax)

    def read_slab(self, name, *, shape=None, offset=None, partition_spec=P(),
                  valid_shape=None, dtype=None):
        if name not in self._fields:
            _refuse(f"{self} has no dataset {name}")
        store = self._fields[name]
        logical = self._logical[name]
        shape = logical if shape is None else tuple(int(v) for v in shape)
        offset = (0,) * len(shape) if offset is None else tuple(int(v) for v in offset)
        valid = shape if valid_shape is None else tuple(int(v) for v in valid_shape)
        spec = tuple(partition_spec)
        raw_spec = tuple(getattr(getattr(store, "sharding", None), "spec", ()))
        store_spec = raw_spec + (None,) * (len(shape) - len(raw_spec))
        dyn_axes = tuple(
            store_spec[a] is None and (a >= len(spec) or spec[a] is None)
            for a in range(len(shape)))
        static_slices = tuple(
            None if dyn_axes[a]
            else (offset[a], max(offset[a], min(offset[a] + shape[a], logical[a])))
            for a in range(len(shape)))
        rep = NamedSharding(self.mesh, P())
        starts = device_put_process_local_cached(np.asarray(offset, np.int32), rep)
        eff_valid = device_put_process_local_cached(
            np.asarray([min(v, max(0, l - o)) for v, l, o in zip(valid, logical, offset)], np.int32),
            rep)
        return _model_read(self.mesh, tuple(store.shape), shape, static_slices, spec)(
            store, starts, eff_valid)


@lru_cache(maxsize=None)
def _model_factor_block(mesh, shape, carrier, nmu):
    """A staged canonical batch as its file dataset holds it: rows < nmu, columns < width."""
    def block(b, width):
        b = b[..., :min(shape[-1], carrier)]
        b = jnp.pad(b, ((0, 0),) * 3 + ((0, carrier - b.shape[-1]),))
        keep = ((jnp.arange(shape[1]) < nmu)[None, :, None, None]
                & (jnp.arange(carrier) < width)[None, None, None, :])
        return jnp.where(keep, b, jnp.zeros((), b.dtype))
    return jax.jit(block, out_shardings=NamedSharding(mesh, P(None, "x", None, "y")))


@lru_cache(maxsize=None)
def _model_pole_block(mesh, shape, kmax):
    """Staged poles as finalization writes them: 1 past K (every column past the batch width is past K)."""
    def block(poles, counts):
        poles = poles[:, :min(kmax, shape[-1])]
        poles = jnp.pad(poles, ((0, 0), (0, kmax - poles.shape[-1])))
        return jnp.where(jnp.arange(kmax)[None, :] < counts[:, None], poles, 1.0)
    return jax.jit(block, out_shardings=NamedSharding(mesh, P()))


@lru_cache(maxsize=None)
def _model_concat(mesh, ndim):
    spec = P(None, "x", None, "y") if ndim == 4 else P()

    def concat_blocks(*blocks):
        return jnp.concatenate(blocks, axis=0)
    return jax.jit(concat_blocks, out_shardings=NamedSharding(mesh, spec))


@lru_cache(maxsize=None)
def _model_read(mesh, store_shape, shape, static_slices, spec):
    """SlabIO read semantics with dynamic runtime starts on unsharded axes (zero all-gather)."""
    ndim = len(shape)
    static_idx = tuple(
        slice(None) if sl is None else slice(sl[0], sl[1]) for sl in static_slices)
    need_static_slice = any(
        sl is not None and (sl[0] != 0 or sl[1] != store_shape[a])
        for a, sl in enumerate(static_slices))

    def take(store, starts, eff_valid):
        value = store[static_idx] if need_static_slice else store
        pads = []
        shifts = []
        for a in range(ndim):
            if static_slices[a] is None:
                sz = min(shape[a], store_shape[a])
                clamped = jnp.minimum(starts[a], store_shape[a] - sz)
                if sz < store_shape[a]:
                    value = jax.lax.dynamic_slice_in_dim(value, clamped, sz, axis=a)
                pads.append((0, shape[a] - sz))
                shifts.append(starts[a] - clamped)
            else:
                lo, hi = static_slices[a]
                pads.append((0, shape[a] - (hi - lo)))
                shifts.append(None)
        if any(p[1] > 0 for p in pads):
            value = jnp.pad(value, tuple(pads))
        for a, sh in enumerate(shifts):
            if sh is not None and shape[a] > 0:
                idx = jnp.minimum(jnp.arange(shape[a], dtype=jnp.int32) + sh, shape[a] - 1)
                value = jax.lax.cond(
                    sh == 0, lambda v: v, lambda v: jnp.take(v, idx, axis=a), value)
        keep = jnp.ones(shape, dtype=bool)
        for a in range(ndim):
            keep = keep & (jax.lax.broadcasted_iota(jnp.int32, shape, a) < eff_valid[a])
        return jnp.where(keep, value, jnp.zeros((), value.dtype))
    return jax.jit(take, out_shardings=NamedSharding(mesh, P(*spec)))


def open_tangential_model(path, *, mesh_xy):
    """Read handle for a finalized model, file or device resident."""
    return path if isinstance(path, ResidentSectorModel) else SlabIO(path, mode="r", mesh=mesh_xy)


def _bank_io(path, mode, mesh, *, expected_bytes=None):
    """The bank's payload handle: the resident arrays or one SlabIO transaction."""
    if isinstance(path, ResidentBankPayload):
        return path
    return SlabIO(path, mode=mode, mesh=mesh, expected_bytes=(expected_bytes if mode == "w" else None))


def open_tangential_bank(path, *, mesh_xy):
    """Read handle for an authenticated bank, file or device resident."""
    return _bank_io(path, "r", mesh_xy)


class RoundReader:
    """One read handle of a bank for every round of a constructor.

    A file bank is ONE ``SlabIO`` read transaction for all rounds (the file is
    opened, its datasets opened and their geometry queried once, not once per
    round and phase). A resident bank keeps its per-phase ``with``: the tier's
    reads are checked and agreed when each phase ends, before the caller uses
    them. ``phase()`` yields the handle for one read phase.
    """

    def __init__(self, path, *, mesh_xy):
        self.path, self.mesh, self._io = path, mesh_xy, None

    def __enter__(self):
        if not isinstance(self.path, ResidentBankPayload):
            self._io = SlabIO(self.path, mode="r", mesh=self.mesh).__enter__()
        return self

    def __exit__(self, *exc):
        io, self._io = self._io, None
        return io.__exit__(*exc) if io is not None else False

    @contextmanager
    def phase(self):
        if isinstance(self.path, ResidentBankPayload):
            with self.path as io:
                yield io
        else:
            if self._io is None:
                _refuse("round reader phase outside its open transaction")
            yield self._io


def line_panel_geometry(meta, *, ordered, photon_bases=None, carrier=None):
    """Families of a bank's line panels: {family: (rows, cross rows or None)}, and
    the per-family state count S (TRS 2: z, conj z; ordered 4: also -z, -conj z).

    A charge bank has one family whose rows are the canonical centroid carrier
    (or ``carrier`` when resident bank payloads stay packed at ``n_packed``).
    A photon bank has C (packed charge rows) and T (packed current rows, three
    Cartesian components per centroid), each with a cross panel on the other
    family's rows: the CT/TC actions on that family's directions.
    """
    states = 4 if ordered else 2
    if photon_bases is None:
        rows = int(meta.mu_basis.n_canonical) if carrier is None else int(carrier)
        return {"charge": (rows, None)}, states
    charge, current = (int(b.n_packed) for b in photon_bases)
    return {"C": (charge, 3 * current), "T": (3 * current, charge)}, states


def tangential_bank_payload_bytes(meta, *, recipe, ordered, nq, mesh_xy, line_widths=None,
                                   photon_extent=None, photon_bases=None, carrier=None):
    """Per-rank bytes of the complete bank payload, an admission bound.

    Dense Wc, dWc/ds at every sample outside the line-panel span
    (``line_panel_span``), the moments M1, M3 (plus M0, M2 ordered), and per
    line sample and family the panel [1+2S, rows, r] (plus [2S, cross rows, r]
    on a photon bank) at the caller's width bound ``line_widths[family]``:
    16 N_q [(2 N_dense + N_m) d^2 + N_line sum_f ((1+2S) n_f + 2S n_f') r_f] / P.
    The caller bounds r by the carrier of the line direction cap, the
    constructor's own admission width for a line support; a multiplet closed
    past the cap stores its actual width. A photon bank (``photon_extent`` =
    its packed extent, ``photon_bases`` its two centroid bases) is always
    ordered and also holds the per-parent ``constant`` and the three [1,d,d]
    static-contact diagnostics (Pi_grid, Drude, TT_contact).
    """
    plan = _bank_plan(recipe)
    p0, p1 = line_panel_span(plan)
    dense = _bank_nsample(plan) - (p1 - p0)
    families, states = line_panel_geometry(meta, ordered=bool(ordered) or photon_extent is not None,
                                           photon_bases=photon_bases, carrier=carrier)
    panel = 0
    for family, (rows, cross) in (families.items() if p1 > p0 else ()):
        width = int(line_widths[family])
        panel += ((1 + 2 * states) * rows + (2 * states * cross if cross else 0)) * width
    panel_bytes = 16 * int(nq) * (p1 - p0) * panel
    if photon_extent is not None:
        tiles = int(nq) * (2 * dense + 5) + 3
        return int((16 * tiles * int(photon_extent)**2 + panel_bytes) // int(mesh_xy.size))
    moments = 4 if ordered else 2
    eff_carrier = int(meta.mu_basis.n_canonical) if carrier is None else int(carrier)
    return int((16 * int(nq) * (2 * dense + moments) * eff_carrier**2 + panel_bytes) // int(mesh_xy.size))


def write_bank_contact(path, fields, *, mesh_xy):
    """Write the photon bank's [1,d,d] static-contact diagnostics, file or resident.

    ``fields`` maps Pi_grid/Drude/TT_contact to face-tiled complex128 arrays.
    """
    with _bank_io(path, "a", mesh_xy) as io:
        for name, value in fields.items():
            if isinstance(io, ResidentBankPayload):
                io.create_dataset(name, shape=value.shape, dtype=np.complex128)
                io.write_slab(name, value, offset=(0,) * value.ndim)
            else:
                io.write_slab(name, value, offset=(0,) * value.ndim, global_shape=value.shape)


_CONSTANT_KIND = "photon_bank_constant_v1"


def write_bank_constant(payload, dest, *, header, mesh_xy):
    """Publish a resident photon bank's per-parent W_infinity-V constant to ``dest``.

    Returns the manifest resource ``dict(path, identity, field, kind, commit)``.
    The file holds dataset ``constant`` [nq,d,d] (Ry, canonical photon order)
    and ``constant_json``: the authenticated bank header plus a commit digest,
    so consumers read the same geometry and symmetry tables as from the bank.
    """
    nq, d = int(header["bank_shape"]["nq"]), int(header["bank_shape"]["d"])
    record = dict(header, constant_kind=_CONSTANT_KIND)
    commit = hashlib.sha256(_json(record).encode()).hexdigest()
    value = payload.read_slab("constant", shape=(nq, d, d), valid_shape=(nq, d, d),
                              offset=(0, 0, 0), dtype=np.complex128,
                              partition_spec=P(None, "x", "y"))
    expected_bytes = int(nq) * int(d) * int(d) * 16
    with SlabIO(str(dest), mode="w", mesh=mesh_xy, expected_bytes=expected_bytes) as io:
        io.write_slab("constant", value, offset=(0, 0, 0), global_shape=(nq, d, d))
        io.write_attr("constant_json", np.bytes_(_json(dict(record, commit=commit))))
    return dict(path=str(Path(dest).resolve()), identity=header["identity"], field="constant",
                kind=_CONSTANT_KIND, commit=commit)


def read_bank_constant_header(resource, *, mesh_xy):
    """Authenticated bank header of a manifest ``constant`` resource (bank or published file)."""
    if resource.get("kind") != _CONSTANT_KIND:
        return validate_tangential_bank(resource["path"], expected_identity=resource["identity"],
                                         mesh_xy=mesh_xy, require_complete=True)
    def read():
        with open_h5_settled(resource["path"], "r") as f:
            raw = f["constant_json"][()]
        return raw.decode() if isinstance(raw, bytes) else str(raw)
    header = json.loads(rank0_read(resource["path"], stage="tangential.constant_header",
                                   read=read))
    _check_identity(header["identity"], resource["identity"])
    if header.pop("commit", None) != resource.get("commit"):
        _refuse("photon bank constant commit mismatch")
    return header


def read_bank_constant(resource, header, *, meta, mesh_xy, q_span=None):
    """The [nq,d,d] face-tiled W_infinity-V constant named by a manifest resource.

    ``q_span`` reads one contiguous parent-q panel ``[lo, hi)`` of it.
    """
    nq, d = int(header["bank_shape"]["nq"]), int(header["bank_shape"]["d"])
    lo, hi = _span(q_span or (0, nq), nq, "constant q_span")
    with SlabIO(resource["path"], mode="r", mesh=mesh_xy) as io:
        if resource.get("kind") != _CONSTANT_KIND:
            return read_tangential_bank(io, (lo, hi), meta=meta, header=header,
                                         fields=("constant",))["constant"]
        return io.read_slab("constant", shape=(hi - lo, d, d), valid_shape=(hi - lo, d, d),
                            offset=(lo, 0, 0), dtype=np.complex128,
                            partition_spec=P(None, "x", "y"))


def _bank_plan(recipe):
    """Validate the resolver's flat native typed point/role arrays.

    The JSON header uses the common complex encoder; decoding that header
    here restores complex128 metadata without defining another record view.
    """
    codes = recipe.get("role_codes")
    names = {"line", "imaginary", "infinity", "held_line", "held_imaginary"}
    if (not isinstance(codes, dict) or set(codes) != names
            or len(set(codes.values())) != len(names)):
        _refuse("scratch plan requires the IINPUTS named role_codes table")
    plan = {}
    for name, dtype in (("z_ry", np.complex128), ("role", np.int8),
                        ("distinct_id", np.int64), ("held", np.bool_)):
        if name not in recipe:
            _refuse(f"scratch plan lacks flat {name} array")
        value = recipe[name]
        if name == "z_ry" and isinstance(value, list):
            value = [complex(v["real"], v["imag"]) if isinstance(v, dict) else v for v in value]
        raw = np.asarray(value)
        # Native producer arrays carry their declared ABI dtype; JSON lists
        # from an authenticated header are decoded to those fixed dtypes.
        if isinstance(value, np.ndarray) and raw.dtype != np.dtype(dtype):
            _refuse(f"scratch plan {name} must have dtype {np.dtype(dtype)}")
        plan[name] = np.asarray(value, dtype=dtype)
    n = plan["z_ry"].size
    if not n or any(value.shape != (n,) for value in plan.values()):
        _refuse("scratch plan arrays must have equal nonempty flat lengths")
    if not np.isin(plan["role"], list(codes.values())).all():
        _refuse("scratch plan has unnamed role codes")
    if np.any(plan["role"] == codes["infinity"]):
        _refuse("infinity is a reserved moment role, not a bank sample")
    finite = plan["role"] != codes["infinity"]
    if (not np.isfinite(plan["z_ry"][finite]).all()
            or np.any(plan["distinct_id"][finite] < 0)):
        _refuse("scratch plan finite evaluation coordinates/IDs are invalid")
    # Infinity directions consume the moment fields, never a Wc sample.
    ids = np.unique(plan["distinct_id"][finite])
    if not len(ids) or not np.array_equal(ids, np.arange(len(ids))):
        _refuse("scratch finite evaluation IDs must be contiguous from zero")
    for idx in ids:
        rows = finite & (plan["distinct_id"] == idx)
        if len(np.unique(plan["z_ry"][rows])) != 1:
            _refuse("scratch evaluation ID aliases different physical points")
        if len(np.unique(plan["held"][rows])) != 1:
            _refuse("scratch evaluation is both held and fitted")
    for name in ("support_pair", "fit_ids", "held_ids"):
        if name not in recipe:
            _refuse(f"scratch plan lacks canonical {name}")
        raw = np.asarray(recipe[name])
        if isinstance(recipe[name], np.ndarray) and raw.dtype != np.int64:
            _refuse(f"scratch plan {name} must have dtype int64")
        plan[name] = np.asarray(raw, dtype=np.int64)
    if plan["support_pair"].shape != (n, 2):
        _refuse("scratch support_pair must have shape (N,2)")
    for name, held in (("fit_ids", False), ("held_ids", True)):
        expected = np.unique(plan["distinct_id"][plan["held"] == held])
        if not np.array_equal(np.sort(plan[name]), expected):
            _refuse(f"scratch {name} contradicts typed role rows")
    plan["role_codes"] = codes
    return plan


def _bank_nsample(plan):
    finite = plan["role"] != plan["role_codes"]["infinity"]
    return len(np.unique(plan["distinct_id"][finite]))


def initialize_tangential_bank(path, *, meta, tables, recipe, identity,
                                mesh_xy, photon_layout=None, mu_bases=None):
    """Create optional construction-resume scratch with no payload marked ready.

    Parameters
    ----------
    path : path-like
        New HDF5 path. Existing files are never truncated.
    meta : object
        Carries the canonical/packed centroid basis and scalar representation.
    tables, recipe, identity : dict or canonical table bundle
        Same authenticated metadata as the compact model. Flat ``z_ry``,
        ``role``, ``distinct_id`` and ``held`` arrays preserve the exact plan.
    mesh_xy : jax.sharding.Mesh
        Named ``x``/``y`` mesh used by the collective SlabIO transport.

    Returns
    -------
    dict
        Header for the unfinalized scratch file. Wc is in Ry, dWc/ds in
        Ry**-1, M1 in Ry**3 and M3 in Ry**5, with s=z_Ry**2.
    """
    from file_io.commit_state import agreed_path_exists

    if (path.header_json is not None if isinstance(path, ResidentBankPayload)
            else agreed_path_exists(path, mesh=mesh_xy)):
        _refuse("scratch bank already exists; validate it before resuming")
    plan = _bank_plan(recipe)
    header = _metadata(meta, tables, recipe, identity, photon=photon_layout is not None)
    if photon_layout is not None:
        photon_layout.assert_mesh(mesh_xy)
        if (mu_bases is None or len(mu_bases) != 2
                or tuple(b.n_logical for b in mu_bases) != photon_layout.logical_extents[:2]):
            _refuse("photon scratch needs both authenticated centroid bases")
        header.update(photon_layout=dict(logical_extents=list(photon_layout.logical_extents),
            carrier_extents=list(photon_layout.carrier_extents), mesh_side=photon_layout.mesh_side,
            ordering=photon_layout.ordering, packed_extent=photon_layout.packed_extent),
            photon_centroid_digests=[_basis_digest(b, meta.fft_grid)
                                     for b in mu_bases],
            n_mu_logical=photon_layout.packed_extent,
            capacity_geometry=dict(_capacity(meta).geometry), representation="photon-ordered-z",
            normalization="Wc=W-W_infinity; constant=W_infinity-V; both current endpoints retained")
    odd = bool(header.get("ordered"))
    if odd:
        # One source of truth for the infinity block: the ordered bank itself.
        header["odd_moments"] = True
    fields = _bank_moment_fields(header)
    parents = (tables["q_irr_full_idx"] if isinstance(tables, dict)
               else tables.q_irr_full_idx)
    nq, nsample, d = len(parents), _bank_nsample(plan), int(header["n_mu_logical"])
    if nq <= 0:
        _refuse("scratch bank requires at least one irreducible q")
    p0, p1 = line_panel_span(plan)
    panel_carrier = (
        path.carrier if isinstance(path, ResidentBankPayload) and photon_layout is None else None
    )
    families, states = line_panel_geometry(
        meta, ordered=odd,
        photon_bases=(mu_bases if photon_layout is not None else None),
        carrier=panel_carrier,
    )
    nodes = ("z", "conj(z)", "-z", "-conj(z)")[:states]
    header["line_panels"] = dict(
        sample_span=[p0, p1],
        samples="fitted supports with Re z != 0; every other sample is stored dense",
        rows={family: rows for family, (rows, _) in families.items()},
        cross_rows={family: cross for family, (_, cross) in families.items() if cross},
        row_order=("canonical centroid carrier" if photon_layout is None else
                   "packed endpoint basis, Cartesian component minor (the sector read's order)"),
        states=list(nodes),
        fields=["Q"] + [f"{kind}@{node}" for node in nodes for kind in ("output", "action")],
        cross_fields=([f"{kind}@{node}" for node in nodes for kind in ("output", "action")]
                      if photon_layout is not None else []),
        directions=("Q: right singular vectors of W(z) above the relative cutoff, at most the line cap, "
                    "whole multiplets; the conj(z) state's direction is O = W(z) Q"),
        output="W at the state's node applied to its direction: W Q, W^H O"
               + (", W_q(-conj z)^H Q, W_q(-conj z) O" if odd else ""),
        action=("dW/dz at the state's node applied to its direction" if odd
                else "dW/ds at the state's node applied to its direction"),
        minus_q_partner=("W_q(-conj z) = conj(W_{-q}(z)) from the exact -q response rows through "
                         "parent q's own V" + (" and the map's contact" if photon_layout is not None else "")
                         if odd else None),
        width={family: [None] * (p1 - p0) for family in families},
        counts={family: np.zeros((nq, p1 - p0), np.int64).tolist() for family in families})
    header.update(
        schema=BANK_SCHEMA, bank_shape={"nq": nq, "nsample": nsample, "d": d},
        bank_sample_plan=plan,
        bank_plan_digest=hashlib.sha256(_json(plan).encode()).hexdigest(),
        sample_written=np.zeros((nq, nsample - (p1 - p0), len(_BANK_SAMPLE_FIELDS)), dtype=bool).tolist(),
        moment_written=np.zeros((nq, len(fields)), dtype=bool).tolist(),
        complete=False, final_commit=None,
        units={"Wc": "Ry", "dWc_ds": "Ry^-1", "M1": "Ry^3", "M3": "Ry^5",
               **({"M0": "Ry^2", "M2": "Ry^4"} if odd else {}),
               **({"constant": "Ry"} if photon_layout is not None else {}),
               "line_output": "Ry", "line_action": "Ry^0 (dW/dz)" if odd else "Ry^-1 (dW/ds)"},
        derivative_variable="s=z_Ry^2",
        moment_convention=("S_m = 2 M_(2m+1); physical M1 and M3; odd M0 (1/z) and M2 (1/z^3), M_k = C_(k+1)/2"
                           if odd else "S_m = 2 M_(2m+1); physical M1 and M3 only"))
    if p1 > p0:
        header["line_written"] = np.zeros((nq, p1 - p0), dtype=bool).tolist()
    header["payload_bytes"] = 16 * nq * (2 * _dense_sample_count(header) + len(fields)) * d * d
    stripe_bytes = int(header["payload_bytes"])
    if stripe_bytes <= 0 and p1 > p0:
        stripe_bytes = max(1, 16 * nq * (p1 - p0) * d * max(1, d // 8))
    with _bank_io(path, "w", mesh_xy, expected_bytes=max(1, stripe_bytes)) as io:
        for field in _bank_sample_fields(header):
            io.create_dataset(field, shape=(nq, _sample_field(header, field)[2], d, d), dtype=np.complex128)
        for field in fields:
            io.create_dataset(field, shape=(nq, d, d), dtype=np.complex128)
        for key, mask in _bank_masks(header).items():
            io.write_attr(key, mask)
        for name in ("z_ry", "role", "distinct_id", "held", "support_pair", "fit_ids", "held_ids"):
            io.write_attr(name, plan[name])
        io.write_attr("role_codes_json", np.bytes_(_json(plan["role_codes"])))
        _write_metadata(io, header)
        _write_header(io, header)
    return header


def validate_tangential_bank(path, *, expected_identity, mesh_xy,
                              require_complete=False, expected_recipe=None, collective=True):
    """Authenticated header of a bank, read and checked once (rank 0).

    A bank file is opened by rank 0 alone, which runs every check of
    ``_validate_bank``; the header, or its refusal, reaches every rank through
    the host control store (``rank0_read``), so P ranks never reopen the file
    the writer just closed at once. Every process must call it in the same
    order. ``collective=False`` reads on this rank alone, for a caller whose
    ranks may decide differently before reaching it (a resume probe of a bank
    an earlier process left).
    """
    def read():
        return _validate_bank(path, expected_identity=expected_identity, mesh_xy=mesh_xy,
                              require_complete=require_complete,
                              expected_recipe=expected_recipe)
    if isinstance(path, ResidentBankPayload) or not collective:
        return read()
    return rank0_read(path, stage="tangential.validate_bank", read=read)


def _validate_bank(path, *, expected_identity, mesh_xy,
                   require_complete=False, expected_recipe=None):
    """Authenticate the scratch plan and per-field commit masks before replay.

    Only small metadata is read. Partial files are resumable, but a consumer
    cannot read a field whose q/sample mask is absent. Finalization follows
    the collective close; a completed bank is immutable. ``expected_recipe``
    additionally binds a preserved producer to the current resolved supports,
    eta, widths and conventions before constructor-only resume.
    """
    import contextlib

    is_resident = isinstance(path, ResidentBankPayload)
    handle_cm = (contextlib.nullcontext(None) if is_resident
                 else open_h5_settled(path, "r"))
    with handle_cm as file:
        header = (_read_header(path) if is_resident
                  else _read_header_from_handle(file, path))
        if header.get("schema") in _RETIRED_BANK_SCHEMAS or "mirror_mode" in header:
            _refuse(f"scratch bank schema {header.get('schema')} is retired: it stores dense W at every "
                    f"line sample and the minus-q partner fields; {BANK_SCHEMA} stores only the "
                    "line-sample direction panels")
        if disk_name(header.get("schema")) != BANK_SCHEMA:
            _refuse("scratch bank schema mismatch")
        _check_identity(header["identity"], expected_identity)
        if hashlib.sha256(_json(header["recipe"]).encode()).hexdigest() != header["recipe_hash"]:
            _refuse("scratch bank recipe digest mismatch")
        if (expected_recipe is not None
                and _json(header["recipe"]) != _json(expected_recipe)):
            _refuse("scratch bank does not match the current resolved recipe")
        plan = _bank_plan(header["bank_sample_plan"])
        digest = hashlib.sha256(_json(plan).encode()).hexdigest()
        if digest != header.get("bank_plan_digest"):
            _refuse("scratch bank sample plan digest mismatch")
        if _json(plan) != _json(_bank_plan(header["recipe"])):
            _refuse("scratch bank stale recipe/roles/held map")
        panels = header.get("line_panels")
        if (not isinstance(panels, dict) or list(panels.get("sample_span", ())) != list(line_panel_span(plan))
                or set(panels.get("rows", {})) != set(panels.get("width", {}))
                or len(panels.get("states", ())) != (4 if header.get("ordered") else 2)
                or bool(panels.get("minus_q_partner")) != bool(header.get("ordered"))):
            _refuse("scratch bank line-panel span/family/state map mismatch")
        shape = header["bank_shape"]
        nq, nsample = int(shape["nq"]), int(shape["nsample"])
        p0, p1 = _panel_span(header)
        masks = _bank_masks(header)
        samples, moments = masks["sample_written"], masks["moment_written"]
        moment_fields = _bank_moment_fields(header)
        units = {"Wc": "Ry", "dWc_ds": "Ry^-1", "M1": "Ry^3", "M3": "Ry^5",
                 "M0": "Ry^2", "M2": "Ry^4", "constant": "Ry"}
        fields = _bank_sample_fields(header) + moment_fields
        if (header.get("derivative_variable") != "s=z_Ry^2"
                or any(header.get("units", {}).get(name) != units[name]
                       for name in fields)):
            _refuse("scratch bank response/derivative convention mismatch")
        if (samples.shape != (nq, nsample - (p1 - p0), len(_BANK_SAMPLE_FIELDS))
                or moments.shape != (nq, len(moment_fields))
                or ("line_written" in masks and masks["line_written"].shape != (nq, p1 - p0))):
            _refuse("scratch bank malformed written masks")
        counts = {family: np.asarray(value, np.int64) for family, value in panels["counts"].items()}
        written = masks.get("line_written", np.zeros((nq, 0), bool))
        for family, width in panels["width"].items():
            if (len(width) != p1 - p0 or counts[family].shape != (nq, p1 - p0)
                    or any((w is None) != (not written[:, i].any()) for i, w in enumerate(width))
                    or np.any(counts[family] < 0)
                    or any(w is not None and np.any(counts[family][:, i] > w) for i, w in enumerate(width))):
                _refuse(f"scratch bank line-panel {family} widths/counts disagree with its commit mask")
        if (nq != header["n_q_irr"] or nsample != _bank_nsample(plan)
                or shape["d"] != header["n_mu_logical"]
                or header["nspinor"] not in ((4,) if "photon_layout" in header else (1, 2, 4))):
            _refuse("scratch bank geometry/representation mismatch")
        # Geometry only: never load a matrix through the metadata handle. A
        # device-resident bank has no file; its masks live in the header above.
        if file is not None:
            # Boolean HDF5 enums are metadata, outside phdf5's numeric ABI.
            for key, mask in masks.items():
                if key not in file or not np.array_equal(file[key][()], mask):
                    _refuse(f"scratch bank {key} transaction mismatch")
            for name in ("z_ry", "role", "distinct_id", "held", "support_pair", "fit_ids", "held_ids"):
                if (name not in file or file[name].shape != plan[name].shape
                        or file[name].dtype != plan[name].dtype
                        or not np.array_equal(file[name][()], plan[name], equal_nan=True)):
                    _refuse(f"scratch bank typed plan {name} digest mismatch")
            if file["role_codes_json"][()].decode() != _json(plan["role_codes"]):
                _refuse("scratch bank role code table mismatch")
            for name in fields:
                geometry = _sample_field(header, name)
                expected = ((nq, geometry[2]) if geometry else (nq,)) + (shape["d"],) * 2
                if (name not in file or file[name].shape != expected
                        or file[name].dtype != np.dtype(np.complex128)
                        or file[name].chunks is not None):
                    _refuse(f"scratch bank {name} schema geometry/dtype/layout mismatch")
            nfields, ncross = len(panels["fields"]), len(panels["cross_fields"])
            for family, widths in panels["width"].items():
                for i, width in enumerate(widths):
                    if width is None:
                        continue
                    expected = [(line_panel_name(family, p0 + i), (nq, nfields, panels["rows"][family], width))]
                    if family in panels["cross_rows"]:
                        expected.append((line_panel_name(family, p0 + i, cross=True),
                                         (nq, ncross, panels["cross_rows"][family], width)))
                    for name, dims in expected:
                        if (name not in file or file[name].shape != dims
                                or file[name].dtype != np.dtype(np.complex128)):
                            _refuse(f"scratch bank {name} line-panel geometry/dtype mismatch")
    complete = _bank_is_complete(header, masks)
    if header.get("complete") and (not complete or not header.get("final_commit")):
        _refuse("scratch bank invalid completion transaction")
    if header.get("complete"):
        precommit = dict(header, final_commit=None)
        if hashlib.sha256(_json(precommit).encode()).hexdigest() != header["final_commit"]:
            _refuse("scratch bank completion digest mismatch")
    if require_complete and not header.get("complete"):
        _refuse("scratch bank is incomplete")
    return header


def write_tangential_bank(path, *, q_span, sample_span=None, Wc=None,
                           dWc_ds=None, M1=None, M3=None, M0=None, M2=None, constant=None,
                           line=None, meta, expected_identity, mesh_xy):
    """Write one bounded q/sample batch and commit masks after collective close.

    Dense sample arrays are complex128 ``[b,a,mu_p,mu_p]`` at
    ``P(None,None,'x','y')`` for a span of dense sample ids; physical moments
    are complex128 ``[b,mu_p,mu_p]`` at ``P(None,'x','y')``. ``line`` is one
    line sample's panels (``_prepare_line_write``). Endpoint conversions go
    through ``meta.mu_basis``; no off-axis Hermitization or rescaling.
    Already committed fields refuse overwrite, including in partial files.
    """
    with tangential_bank_writer(path, meta=meta, expected_identity=expected_identity,
                                 mesh_xy=mesh_xy) as (_, header, write):
        if not (_bank_is_complete(header)
                and line is None
                and all(value is None for value in (Wc, dWc_ds, M1, M3, M0, M2, constant))):
            write(q_span=q_span, sample_span=sample_span, Wc=Wc, dWc_ds=dWc_ds,
                  M1=M1, M3=M3, M0=M0, M2=M2, constant=constant, line=line)
    return header


@contextmanager
def tangential_bank_writer(path, *, meta, expected_identity, mesh_xy,
                           omit_held: bool = False,
                           line_conjugate_direction: str | None = None):
    """One collective transaction for bounded slices of one frequency.

    Yield the existing read handle, authenticated header and slice writer.
    Every slice drains before releasing its staging array. Masks publish only
    after a successful transaction; final completion still follows close.
    """
    error = None
    try:
        header = validate_tangential_bank(path, expected_identity=expected_identity, mesh_xy=mesh_xy)
        _check_basis(meta, header)
        if mesh_xy is not meta.mu_basis.mesh_xy:
            _refuse("writer mesh differs from packed basis mesh")
        if header.get("complete"):
            _refuse("completed scratch bank is immutable")
    except Exception as exc:
        error = exc
    # Every serial metadata reader must close before any collective writer opens.
    agree_io_refusal(error, path=str(path), stage="tangential.bank_writer")
    if omit_held:
        header["held_samples_omitted"] = True
    if line_conjugate_direction is not None:
        if line_conjugate_direction not in ("output", "conj_q"):
            _refuse(f"unknown line_conjugate_direction {line_conjugate_direction!r}")
        header["line_panels"]["conjugate_direction"] = str(line_conjugate_direction)
    with _bank_io(path, "a", mesh_xy) as io:
        def write(**fields):
            prepared = _prepare_bank_write(header, meta=meta, mesh_xy=mesh_xy, **fields)
            _write_bank_payload(io, header, meta, prepared)
        yield io, header, write
        _write_bank_masks(io, header)
    _complete_bank(path, header)


def _write_bank_masks(io, header):
    """Publish drained payload masks within the open collective handle."""
    for key, mask in _bank_masks(header).items():
        io.write_attr(key, mask)
    _write_header(io, header)


def _complete_bank(path, header):
    """Stamp a fully written bank only after its collective handle closes."""
    if _bank_is_complete(header):
        header["complete"] = True
        header["final_commit"] = hashlib.sha256(_json(header).encode()).hexdigest()
        _stamp_header(path, header, "tangential_bank.complete")


def _validate_and_admit_bank_array(
    name, value, expected, spec, *, mesh_xy, basis, ledger,
    convert_kind=None, convert_axis=1,
):
    """Validate shape/dtype/sharding and admit one bank write payload."""
    if tuple(value.shape) != expected or np.dtype(value.dtype) != np.dtype(np.complex128):
        _refuse(f"scratch {name} requires complex128 shape {expected}, got {tuple(value.shape)}")
    if not isinstance(value, jax.Array) or not value.sharding.is_equivalent_to(
            NamedSharding(mesh_xy, spec), value.ndim):
        _refuse(f"scratch {name} requires NamedSharding(mesh_xy, {spec})")
    if convert_kind == "operator":
        arg, output, temporary = _conversion_bytes(basis, value.shape, spec, unpack=True, operator=True)
    elif convert_kind == "axis":
        arg, output, temporary = _conversion_bytes(basis, value.shape, spec, unpack=True, axis=convert_axis)
    else:
        arg = output = _local_bytes(value.shape, value.dtype, mesh_xy, spec)
        temporary = 0
    _admit(ledger, "write_bank_" + name, output, temporary + arg,
           device_panel=max(arg, output), native_host=True)


def _prepare_line_write(header, line, *, q0, q1, meta, mesh_xy, ledger):
    """Validate/admit one line sample's panels for parents [q0, q1)."""
    panels_meta = header["line_panels"]
    p0, p1 = _panel_span(header)
    sample = int(line["sample"])
    if not p0 <= sample < p1:
        _refuse(f"line sample {sample} outside the line-panel span [{p0}, {p1})")
    if set(line["panels"]) != set(panels_meta["rows"]) or set(line.get("cross") or {}) != set(panels_meta["cross_rows"]):
        _refuse("line write must carry every family's panels (and cross panels on a photon bank)")
    if np.asarray(header["line_written"], bool)[q0:q1, sample - p0].any():
        _refuse(f"line sample {sample} span already committed")
    charge = "photon_layout" not in header
    basis = meta.mu_basis
    spec = P(None, None, "x", "y")
    pending = []
    for family, array in line["panels"].items():
        width = int(array.shape[-1])
        stored = panels_meta["width"][family][sample - p0]
        if stored is not None and int(stored) != width:
            _refuse(f"line sample {sample} family {family} width {width} differs from its first write {stored}")
        counts = np.asarray(line["counts"][family], np.int64)
        if counts.shape != (q1 - q0,) or np.any(counts < 0) or np.any(counts > width):
            _refuse(f"line sample {sample} family {family} counts must be [b] within [0, {width}]")
        rows = basis.n_packed if charge else panels_meta["rows"][family]
        arrays = [(line_panel_name(family, sample), array, (q1 - q0, len(panels_meta["fields"]), rows, width))]
        if family in panels_meta["cross_rows"]:
            arrays.append((line_panel_name(family, sample, cross=True), line["cross"][family],
                           (q1 - q0, len(panels_meta["cross_fields"]), panels_meta["cross_rows"][family], width)))
        for name, value, expected in arrays:
            _validate_and_admit_bank_array(
                name, value, expected, spec, mesh_xy=mesh_xy, basis=basis, ledger=ledger,
                convert_kind="axis" if (charge and not name.endswith("_cross")) else None,
                convert_axis=2)
            pending.append((family, name, value, counts))
    return sample, pending


def _prepare_bank_write(header, *, q_span, meta, mesh_xy,
                        sample_span=None, Wc=None, dWc_ds=None,
                        M1=None, M3=None, M0=None, M2=None, constant=None, line=None):
    """Validate/admit a packed span before mutating a bank."""
    _check_basis(meta, header)
    if mesh_xy is not meta.mu_basis.mesh_xy:
        _refuse("writer mesh differs from packed basis mesh")
    if header.get("complete"):
        _refuse("completed scratch bank is immutable")
    shape = header["bank_shape"]
    q0, q1 = _span(q_span, shape["nq"], "q_span")
    has_samples = any(v is not None for v in (Wc, dWc_ds))
    if has_samples and sample_span is None:
        _refuse("scratch sample write requires explicit sample_span")
    if not has_samples and sample_span is not None:
        _refuse("sample_span supplied without sample payload")
    a0, a1 = (_span(sample_span, shape["nsample"], "sample_span")
              if has_samples else (0, 0))
    rows = dense_sample_rows(header, range(a0, a1)) if has_samples else []
    if rows and rows != list(range(rows[0], rows[0] + len(rows))):
        _refuse(f"dense sample_span {(a0, a1)} straddles the line-panel span")
    pending = [(name, value) for name, value in
               (("Wc", Wc), ("dWc_ds", dWc_ds), ("M1", M1), ("M3", M3),
                ("M0", M0), ("M2", M2), ("constant", constant))
               if value is not None]
    if not pending and line is None:
        _refuse("scratch write has no payload")
    basis = meta.mu_basis
    ledger = _capacity(meta)
    _check_io_capacity(ledger, basis.mesh_xy, header)
    if "photon_layout" not in header and int(basis.n_logical) != int(shape["d"]):
        _refuse("scratch centroid extent mismatch")
    masks = _bank_masks(header)
    for name, array in pending:
        geometry = _sample_field(header, name)
        sample = geometry is not None
        if not sample and name not in _bank_moment_fields(header):
            _refuse(f"scratch bank has no {name} field (odd moments belong to an ordered bank)")
        marked = (masks[geometry[0]][q0:q1, rows[0]:rows[-1] + 1, geometry[1]] if sample
                  else masks["moment_written"][q0:q1, _bank_moment_fields(header).index(name)])
        if marked.any():
            _refuse(f"scratch {name} span already committed")
        expected = ((q1 - q0, a1 - a0) if sample else (q1 - q0,)) + (
            (shape["d"],) * 2 if "photon_layout" in header else (basis.n_packed,) * 2)
        spec = P(None, None, "x", "y") if sample else P(None, "x", "y")
        _validate_and_admit_bank_array(
            name, array, expected, spec, mesh_xy=mesh_xy, basis=basis, ledger=ledger,
            convert_kind=None if "photon_layout" in header else "operator")
    line = (None if line is None else
            _prepare_line_write(header, line, q0=q0, q1=q1, meta=meta, mesh_xy=mesh_xy, ledger=ledger))
    return q0, q1, rows, pending, line, masks


def _write_bank_payload(io, header, meta, prepared):
    """Write admitted spans; caller publishes masks after the queue drains.

    The prepared arrays carry the public writer's units and face shardings.
    Authentication/admission stays in the common preparation owner.
    """
    q0, q1, rows, pending, line, masks = prepared
    shape, basis = header["bank_shape"], meta.mu_basis
    is_resident = isinstance(io, ResidentBankPayload)
    keep_packed = (is_resident
                   and "photon_layout" not in header
                   and not basis.is_identity
                   and int(basis.n_packed) == int(io.carrier))
    for name, array in pending:
        geometry = _sample_field(header, name)
        spec = P(None, None, 'x', 'y') if geometry else P(None, 'x', 'y')
        disk_shape = ((shape["nq"], geometry[2]) if geometry
                      else (shape["nq"],)) + (shape["d"], shape["d"])
        io.create_dataset(name, shape=disk_shape, dtype=np.complex128)
        offset = (q0, rows[0], 0, 0) if geometry else (q0, 0, 0)
        if keep_packed:
            io._packed_fields.add(name)
            io.write_slab(name, array, offset=offset, require_finite=True,
                          active_mask=basis.active_mask)
        else:
            canonical = array if "photon_layout" in header else basis.unpack_operator(array, spec=spec)
            io.write_slab(name, canonical, offset=offset, require_finite=True)
            # SlabIO's write queue owns canonical until drained. Drain each
            # field on SlabIO so endpoint staging cannot accumulate across fields;
            # ResidentBankPayload stages/detaches shards inside write_slab() so
            # cross-field async file writes overlap cleanly until read/sync/exit.
            if not is_resident:
                io.sync_writes()
            del canonical
        if geometry:
            key, column, _ = geometry
            masks[key][q0:q1, rows[0]:rows[-1] + 1, column] = True
        else:
            masks["moment_written"][q0:q1, _bank_moment_fields(header).index(name)] = True
    if line is not None:
        sample, arrays = line
        panels = header["line_panels"]
        p0 = _panel_span(header)[0]
        spec = P(None, None, "x", "y")
        for family, name, array, counts in arrays:
            charge = "photon_layout" not in header and not name.endswith("_cross")
            if charge and keep_packed:
                io.create_dataset(name, shape=(shape["nq"],) + tuple(array.shape[1:]), dtype=np.complex128)
                io._packed_fields.add(name)
                io.write_slab(name, array, offset=(q0, 0, 0, 0), require_finite=True,
                              active_mask=basis.active_mask)
            else:
                value = basis.unpack_axis(array, 2, spec=spec) if charge else array
                io.create_dataset(name, shape=(shape["nq"],) + tuple(value.shape[1:]), dtype=np.complex128)
                io.write_slab(name, value, offset=(q0, 0, 0, 0), require_finite=True)
                if not is_resident:
                    io.sync_writes()
                del value
            if not name.endswith("_cross"):
                panels["width"][family][sample - p0] = int(array.shape[-1])
                table = np.asarray(panels["counts"][family], np.int64)
                table[q0:q1, sample - p0] = counts
                panels["counts"][family] = table.tolist()
        masks["line_written"][q0:q1, sample - p0] = True
        header["payload_bytes"] = int(header["payload_bytes"]) + sum(
            16 * int(np.prod(array.shape)) for _, _, array, _ in arrays)
    for key, mask in masks.items():
        header[key] = mask.tolist()


_BATCH_LAYOUT = ("x", "y")


def _bank_layout(partition_spec):
    """Reader layout from the caller's spec: None is the face; P(('x','y'), None, ...) is batch layout."""
    if partition_spec is None:
        return "face"
    spec = tuple(partition_spec)
    lead = spec[0] if spec else None
    if (isinstance(lead, (tuple, list)) and tuple(lead) == _BATCH_LAYOUT
            and all(entry is None for entry in spec[1:])):
        return "batch"
    _refuse(f"scratch bank partition_spec must be None (face tiles) or P(('x','y'), None, ...) "
            f"(batch layout); got {partition_spec}")


def _swap_face_to_batch_4d(move, a):
    return jnp.swapaxes(move(jnp.swapaxes(a, 0, 1)), 0, 1)


@lru_cache(maxsize=None)
def _bank_face_to_batch_4d(mesh):
    from common.staged_reshard import face_to_batch_reshard
    move = face_to_batch_reshard(mesh, lead=1)

    def _bank_face_to_batch_4d_fn(a):
        return _swap_face_to_batch_4d(move, a)

    return jax.jit(_bank_face_to_batch_4d_fn)


def _to_batch_layout(mesh, value):
    """Staged face -> batch layout for a [B, (S,), mu, nu] bank stack."""
    from common.staged_reshard import face_to_batch_reshard
    return face_to_batch_reshard(mesh)(value) if value.ndim == 3 else _bank_face_to_batch_4d(mesh)(value)


@lru_cache(maxsize=None)
def _bank_stack_rows(mesh, spec):
    """Concatenate per-parent reads on the replicated leading axis, pinned to their layout."""
    def stack_rows(rows):
        return jnp.concatenate(rows, axis=0)
    return jax.jit(stack_rows, out_shardings=NamedSharding(mesh, spec))


@lru_cache(maxsize=None)
def _bank_reshape_concat_columns(mesh, spec, prefix, height, width):
    """Fuse per-column reshape + column concatenation inside one compiled program."""
    col_shape = tuple(int(v) for v in prefix) + (int(height), int(width))

    def concat_cols(*values):
        return jnp.concatenate([v.reshape(col_shape) for v in values], axis=-1)
    return jax.jit(concat_cols, out_shardings=NamedSharding(mesh, spec))


@lru_cache(maxsize=None)
def _reorder_to_batch(mesh, ndim):
    """Fuse axis-0 parent reorder + staged face->batch exchange (no eager jnp.take)."""
    from common.staged_reshard import face_to_batch_reshard
    if ndim == 3:
        move = face_to_batch_reshard(mesh)

        def _bank_reorder_to_batch_3d(v, idx):
            return move(jnp.take(v, idx, axis=0))

        return jax.jit(_bank_reorder_to_batch_3d)
    move = face_to_batch_reshard(mesh, lead=1)

    def _bank_reorder_to_batch_4d(v, idx):
        return _swap_face_to_batch_4d(move, jnp.take(v, idx, axis=0))

    return jax.jit(_bank_reorder_to_batch_4d)


@lru_cache(maxsize=None)
def _resident_sector_select(mesh, ndim, starts, widths):
    """Local C/T rectangle of each rank's photon face tile, still face tiled."""
    from jax import shard_map
    spec = P(*((None,) * (ndim - 2)), "x", "y")

    def local(tile):
        return tile[..., starts[0]:starts[0] + widths[0], starts[1]:starts[1] + widths[1]]
    return jax.jit(shard_map(local, mesh=mesh, in_specs=spec, out_specs=spec, check_vma=False))


def _read_photon_bank_sector(io, name, prefix, offset, spec, header, sector, ledger, retained):
    """Read only C/T rectangles; never load the full photon panel to slice it.

    Native union reads select the row windows. Each column window is one
    union read; JAX joins those columns while retaining the requested face
    or parent layout. The resulting axis order is the stored mesh-major
    channel order restricted to the named family (including zero padding).
    """
    layout = header["photon_layout"]
    side = int(layout["mesh_side"])
    c, t = (int(v)//side for v in layout["carrier_extents"][:2])
    stride = c+3*t
    widths = tuple(c if family == "C" else 3*t for family in sector)
    starts = tuple(0 if family == "C" else c for family in sector)
    output_shape = prefix+(side*widths[0],side*widths[1])
    output_bytes = _local_bytes(output_shape,np.complex128,io.mesh,spec)
    if isinstance(io, ResidentBankPayload):
        # The mesh-interleaved carrier puts each rank's C and T rows in its
        # own face tile, so a sector rectangle is a local slice of that tile.
        d = side*stride
        face = P(*((None,)*len(prefix)), 'x', 'y')
        full = _local_bytes(prefix+(d,d),np.complex128,io.mesh,face)
        _admit(ledger,"read_bank_sector_"+name,retained+output_bytes,output_bytes+full,
               device_panel=output_bytes)
        value = io.read_slab(name, shape=prefix+(d,d), valid_shape=prefix+(d,d),
                             offset=offset, dtype=np.complex128, partition_spec=face)
        value = _resident_sector_select(io.mesh, len(prefix)+2, starts, widths)(value)
        if spec is None or tuple(spec) == tuple(face):
            return value
        return _to_batch_layout(io.mesh, value)
    _admit(ledger,"read_bank_sector_"+name,retained+output_bytes,output_bytes,
           device_panel=output_bytes,native_host=True,io=io)
    columns = []
    for column in range(side):
        shape = prefix+widths
        offsets = [offset[:-2]+(row*stride+starts[0],column*stride+starts[1])
                   for row in range(side)]
        array = io.read_slabs(name,shape=shape,offsets=np.asarray(offsets,np.int64),
            valid_shapes=np.asarray([shape]*side,np.int64),partition_spec=spec,
            window_axis=len(prefix),dtype=np.complex128)
        columns.append(array)
    return _bank_reshape_concat_columns(
        io.mesh, spec, prefix, side * widths[0], widths[1])(*columns)


def _parent_runs(ids, layout, mesh):
    """Read runs for a parent id list: (runs, contiguous, interval); see read_tangential_bank."""
    contiguous = ids == list(range(ids[0], ids[0] + len(ids)))
    # Ordered parent rounds can permute a complete interval and pad it with
    # repeated parents. Read that interval once, then restore the round order
    # on the already sharded face before the existing face-to-batch exchange.
    # The interval has no more rows than the old per-parent read stack.
    interval = (layout == "batch" and not contiguous
                and len(set(ids)) == max(ids) - min(ids) + 1)
    ranks = int(mesh.shape["x"]) * int(mesh.shape["y"])
    if layout == "batch" and len(ids) % ranks:
        _refuse(f"batch-layout bank read needs a multiple of {ranks} parents, got {len(ids)}")
    if contiguous:
        runs = [(ids[0], len(ids))]
    elif interval:
        runs = [(min(ids), max(ids)-min(ids)+1)]
    else:
        runs = [(q, 1) for q in ids]
    return runs, contiguous, interval


def _parent_ids(header, q_span, q_ids):
    shape = header["bank_shape"]
    if (q_span is None) == (q_ids is None):
        _refuse("scratch bank read takes exactly one of q_span or q_ids")
    if q_ids is None:
        q0, q1 = _span(q_span, shape["nq"], "q_span")
        return list(range(q0, q1))
    ids = [int(v) for v in q_ids]
    if not ids or any(isinstance(v, (bool, np.bool_)) for v in q_ids) or any(
            not 0 <= v < shape["nq"] for v in ids):
        _refuse(f"q_ids out of bounds or empty: {list(q_ids)}, extent {shape['nq']}")
    return ids


def _restore_parent_order(value, ids, layout, contiguous, interval, mesh):
    if layout == "batch" and not contiguous:
        if interval:
            idx_d = device_put_process_local_cached(
                np.asarray(ids, np.int32) - np.int32(min(ids)),
                NamedSharding(mesh, P()))
            return _reorder_to_batch(mesh, value.ndim)(value, idx_d)
        value = _to_batch_layout(mesh, value)
    return value


def _bank_read_context(io, q_span, q_ids, *, meta, header, partition_spec):
    """Shared bank-read authentication, layout and parent-run planning."""
    if disk_name(header.get("schema")) != BANK_SCHEMA:
        _refuse("scratch bank reader schema mismatch")
    basis = _check_basis(meta, header)
    mesh = basis.mesh_xy
    if io.mesh is not mesh:
        _refuse("reader mesh differs from packed basis mesh")
    layout = _bank_layout(partition_spec)
    ids = _parent_ids(header, q_span, q_ids)
    runs, contiguous, interval = _parent_runs(ids, layout, mesh)
    ledger = _capacity(meta)
    _check_io_capacity(ledger, mesh, header)
    return basis, mesh, ledger, layout, ids, runs, contiguous, interval


def _bank_assemble(packed, *, mesh, spec, ids, layout, contiguous, interval):
    value = packed[0] if len(packed) == 1 else _bank_stack_rows(mesh, spec)(tuple(packed))
    del packed[:]
    return _restore_parent_order(value, ids, layout, contiguous, interval, mesh)


def _execute_bank_multi(io, ledger, entries, label, *, check_ranks=False):
    """Admit and execute a batch of planned bank reads via one ``io.read_multi``."""
    specs = {spec for _, spec, _, _, _, _ in entries}
    ranks = {len(req["shape"]) for _, _, parts, _, _, _ in entries for req, _ in parts}
    if len(specs) != 1 or (check_ranks and len(ranks) != 1):
        _refuse("round sample read needs one layout and one rank for every field and line panel")
    spec, = specs
    prices = [price for _, _, parts, _, _, _ in entries for _, price in parts]
    args = [arg for arg, _, _ in prices]
    resident = max(sum(args[k:]) + sum(o for _, o, _ in prices[:k + 1]) for k in range(len(prices)))
    _admit(ledger, label, resident, max(t for _, _, t in prices),
           device_panel=sum(args), native_host=True, io=io)
    if isinstance(io, ResidentBankPayload):
        out = []
        for _, _, parts, _, assemble, (pack_basis, pack_kind) in entries:
            packed = [
                io.read_slab_packed(
                    req["name"], shape=req["shape"], offset=req["offset"],
                    dtype=req["dtype"], partition_spec=spec,
                    valid_shape=req.get("valid_shape"),
                    basis=pack_basis, pack_kind=pack_kind)
                for req, _ in parts
            ]
            out.append(assemble(packed))
        return out
    values = io.read_multi([req for _, _, parts, _, _, _ in entries for req, _ in parts],
                           partition_spec=spec)
    out, k = [], 0
    for _, _, parts, pack, assemble, _ in entries:
        packed = []
        for j in range(k, k + len(parts)):
            packed.append(pack(values[j]))
            values[j] = None
        out.append(assemble(packed))
        k += len(parts)
    return out


def _dense_plan(io, q_span, *, meta, header, sample_span, sample_ids, fields, q_ids,
                partition_spec, sector):
    """Validated read requests of committed bank fields (no I/O)."""
    basis, mesh, ledger, layout, ids, runs, contiguous, interval = _bank_read_context(
        io, q_span, q_ids, meta=meta, header=header, partition_spec=partition_spec)
    fields = tuple(fields)
    if not fields or len(set(fields)) != len(fields) or any(
            f not in _bank_sample_fields(header) + _bank_moment_fields(header) for f in fields):
        _refuse("scratch bank fields must be distinct Wc/dWc_ds/M1/M3 names "
                "(M0/M2 on an ordered bank)")
    shape = header["bank_shape"]
    if sector is not None and ("photon_layout" not in header or len(sector) != 2
                              or any(v not in ("C", "T") for v in sector)):
        _refuse("sector bank read requires photon metadata and endpoint labels C/T")
    need_samples = any(_sample_field(header, name) for name in fields)
    if need_samples and (sample_span is None) == (sample_ids is None):
        _refuse("scratch sample read requires exactly one of sample_span or sample_ids")
    rows = []
    if need_samples:
        if sample_ids is None:
            a0, a1 = _span(sample_span, shape["nsample"], "sample_span")
            sample_ids = range(a0, a1)
        rows = dense_sample_rows(header, sample_ids)
        if not rows or rows != list(range(rows[0], rows[0] + len(rows))):
            _refuse(f"dense samples {list(sample_ids)} are not one contiguous row span")
    if "photon_layout" not in header and int(basis.n_logical) != int(shape["d"]):
        _refuse("scratch centroid extent mismatch")
    masks = _bank_masks(header)
    unique = sorted(set(ids))
    for name in fields:
        geometry = _sample_field(header, name)
        marked = (masks[geometry[0]][unique, rows[0]:rows[-1] + 1, geometry[1]] if geometry
                  else masks["moment_written"][unique, _bank_moment_fields(header).index(name)])
        if not marked.all():
            _refuse(f"scratch bank {name} requested span is incomplete")
    entries = []
    for name in fields:
        sample = _sample_field(header, name) is not None
        face = P(None, None, "x", "y") if sample else P(None, "x", "y")
        spec = face if layout == "face" or not contiguous else (
            P(_BATCH_LAYOUT, None, None, None) if sample else P(_BATCH_LAYOUT, None, None))
        already_packed = isinstance(io, ResidentBankPayload) and name in io._packed_fields
        pack_kind = (None if ("photon_layout" in header or already_packed or basis.is_identity)
                     else "operator")
        parts = []
        for q, count in runs:
            prefix = (count, len(rows)) if sample else (count,)
            offset = (q, rows[0], 0, 0) if sample else (q, 0, 0)
            if sector is not None:
                parts.append((dict(prefix=prefix, offset=offset), None))
                continue
            d = (shape["d"] if "photon_layout" in header
                 else (basis.n_packed if already_packed else basis.n_canonical))
            logical = shape["d"] if "photon_layout" in header else basis.n_logical
            if "photon_layout" in header or already_packed:
                local_b = _local_bytes(prefix + (d, d), np.complex128, mesh, spec)
                temp_b = local_b if (already_packed and layout == "batch") else 0
                price = (local_b, local_b, temp_b)
            else:
                price = _conversion_bytes(basis, prefix + (d, d), spec, unpack=False, operator=True)
            parts.append((dict(name=name, shape=prefix + (d, d), valid_shape=prefix + (logical, logical),
                               offset=offset, dtype=np.complex128), price))

        def pack(value, spec=spec, pack_kind=pack_kind):
            return value if pack_kind is None else basis.pack_operator(value, spec=spec)

        def assemble(packed, spec=spec):
            return _bank_assemble(packed, mesh=mesh, spec=spec, ids=ids,
                                  layout=layout, contiguous=contiguous, interval=interval)
        entries.append((name, spec, parts, pack, assemble, (basis, pack_kind)))
    return ledger, entries


def read_tangential_bank(io, q_span=None, *, meta, header, sample_span=None, sample_ids=None,
                          fields=("Wc", "dWc_ds"), q_ids=None, partition_spec=None, sector=None):
    """Read committed bounded scratch fields into packed distributed operators.

    Returns a plain dict of complex128 arrays. Dense samples require explicit
    ``sample_span`` (a contiguous id span) or ``sample_ids`` (ids whose dense
    rows are contiguous, e.g. the fitted samples on either side of the
    line-panel span); no implicit all-bank read is offered, and a line-panel
    sample is read with ``read_line_panels``. The caller authenticates
    ``header`` before opening ``io``.

    Parents are a contiguous ``q_span`` or a list ``q_ids`` (repeats allowed:
    a round's synthetic slots repeat its last parent); the leading axis of
    every field follows that order. ``partition_spec`` chooses the layout:
    ``None`` returns face tiles (``[q, s, mu_X, nu_Y]`` samples,
    ``[q, mu_X, nu_Y]`` moments); ``P(('x','y'), None, ...)`` returns batch
    layout, whole matrices on the rank that owns each parent (rank
    ``x*Py + y`` owns rows ``[r*q/P, (r+1)*q/P)``), for which the number of
    parents must be a multiple of P. A contiguous ascending run is one
    collective read in the requested layout: in batch layout each rank reads
    only its own whole rows. A permuted complete interval is read once in face
    layout, reordered, then moved to batch layout by the staged x-then-y
    exchange. Sparse lists use one face read per parent. Values are identical
    either way.
    """

    ledger, entries = _dense_plan(io, q_span, meta=meta, header=header, sample_span=sample_span,
                                  sample_ids=sample_ids, fields=fields, q_ids=q_ids,
                                  partition_spec=partition_spec, sector=sector)
    mesh = meta.mu_basis.mesh_xy
    out = {}
    retained = 0
    for name, spec, parts, pack, assemble, (pack_basis, pack_kind) in entries:
        packed = []
        for request, price in parts:
            if sector is not None:
                row = _read_photon_bank_sector(io, name, request["prefix"], request["offset"], spec,
                                               header, sector, ledger, retained)
                retained += _local_bytes(row.shape, row.dtype, mesh, spec)
                packed.append(row)
                continue
            arg, output, temporary = price
            _admit(ledger,"read_bank_"+name,retained+arg+output,temporary,
                   device_panel=arg,native_host=True,io=io)
            if isinstance(io, ResidentBankPayload):
                packed.append(io.read_slab_packed(
                    name, shape=request["shape"], valid_shape=request["valid_shape"],
                    offset=request["offset"], dtype=np.complex128, partition_spec=spec,
                    basis=pack_basis, pack_kind=pack_kind))
            else:
                canonical = io.read_slab(
                    name, shape=request["shape"], valid_shape=request["valid_shape"],
                    offset=request["offset"], dtype=np.complex128, partition_spec=spec)
                packed.append(pack(canonical))
                del canonical
            retained += output
        out[name] = assemble(packed)
    return out


def read_round_samples(io, q_span=None, *, meta, header, fields, sample_span=None, sample_ids=None,
                       q_ids=None, partition_spec=None, line_family=None, line_samples=()):
    """A round's committed bank fields and line panels in ONE collective read.

    ``(dense, line)``: ``dense`` is :func:`read_tangential_bank`'s dict for
    ``fields`` and ``line`` is :func:`read_line_panel_round`'s dict for
    ``line_samples`` of ``line_family`` (empty without samples); every value
    is exactly what those readers return (one plan each). All their parent
    runs go to ``io.read_multi`` together, so they share one rank: sample
    fields with line panels (4-D), or moment fields alone (3-D). No sector
    reads (the photon sector reader keeps its own route).

    Device bytes: the read's outputs are the raw fields and panels; each is
    packed and released in turn, so the store admits the worst point of that
    sequence (raw parts not yet packed, packed parts so far, the part's
    conversion temporary). On an identity basis the outputs are the values.
    """
    line_samples = [int(v) for v in line_samples]
    ledger, entries = _dense_plan(io, q_span, meta=meta, header=header, sample_span=sample_span,
                                  sample_ids=sample_ids, fields=fields, q_ids=q_ids,
                                  partition_spec=partition_spec, sector=None)
    lines = [_line_panel_plan(io, q_span, meta=meta, header=header, family=line_family,
                              sample=sid, cross=False, q_ids=q_ids, partition_spec=partition_spec)[1]
             for sid in line_samples]
    label = "read_round_" + "_".join(name for name, *_ in entries) + (
        f"_line{len(lines)}" if lines else "")
    out = _execute_bank_multi(io, ledger, entries + lines, label, check_ranks=True)
    dense = {name: value for (name, *_), value in zip(entries, out)}
    return dense, dict(zip(line_samples, out[len(entries):]))


def _line_panel_plan(io, q_span, *, meta, header, family, sample, cross, q_ids, partition_spec):
    """Validated read requests of one line sample's panels (no I/O)."""
    basis, mesh, ledger, layout, ids, runs, contiguous, interval = _bank_read_context(
        io, q_span, q_ids, meta=meta, header=header, partition_spec=partition_spec)
    panels = header["line_panels"]
    p0, p1 = _panel_span(header)
    sample = int(sample)
    if not p0 <= sample < p1 or family not in panels["rows"]:
        _refuse(f"no line panels for family {family} at sample {sample}")
    if cross and family not in panels["cross_rows"]:
        _refuse(f"family {family} has no cross panel")
    if not np.asarray(header["line_written"], bool)[sorted(set(ids)), sample - p0].all():
        _refuse(f"line sample {sample} requested parents are incomplete")
    width = int(panels["width"][family][sample - p0])
    charge = "photon_layout" not in header and not cross
    fields = len(panels["cross_fields" if cross else "fields"])
    name = line_panel_name(family, sample, cross=cross)
    already_packed = isinstance(io, ResidentBankPayload) and name in io._packed_fields
    rows = (basis.n_packed if (charge and already_packed)
            else (panels["cross_rows"][family] if cross else panels["rows"][family]))
    spec = (P(None, None, "x", "y") if layout == "face" or not contiguous
            else P(_BATCH_LAYOUT, None, None, None))
    parts = []
    for q, count in runs:
        shape = (count, fields, rows, width)
        if charge and not already_packed:
            price = _conversion_bytes(basis, shape, spec, unpack=False, axis=2)
        else:
            local_b = _local_bytes(shape, np.complex128, mesh, spec)
            temp_b = local_b if (already_packed and layout == "batch") else 0
            price = (local_b, local_b, temp_b)
        parts.append((dict(name=name, shape=shape, valid_shape=shape, offset=(q, 0, 0, 0),
                           dtype=np.complex128), price))

    pack_kind = ("axis2" if (charge and not already_packed and not basis.is_identity) else None)

    def pack(value):
        return basis.pack_axis(value, 2, spec=spec) if pack_kind is not None else value

    def assemble(packed):
        counts = np.asarray(panels["counts"][family], np.int64)[ids, sample - p0]
        return (_bank_assemble(packed, mesh=mesh, spec=spec, ids=ids,
                               layout=layout, contiguous=contiguous, interval=interval), counts)
    return ledger, (name, spec, parts, pack, assemble, (basis, pack_kind))


def read_line_panels(io, q_span=None, *, meta, header, family, sample, cross=False,
                     q_ids=None, partition_spec=None):
    """One line sample's panels for one family and their retained counts."""
    ledger, (name, spec, parts, pack, assemble, (pack_basis, pack_kind)) = _line_panel_plan(
        io, q_span, meta=meta, header=header, family=family, sample=sample, cross=cross,
        q_ids=q_ids, partition_spec=partition_spec)
    packed, retained = [], 0
    for request, (arg, output, temporary) in parts:
        _admit(ledger, "read_" + name, retained + arg + output, temporary,
               device_panel=arg, native_host=True, io=io)
        if isinstance(io, ResidentBankPayload):
            packed.append(io.read_slab_packed(
                request["name"], shape=request["shape"],
                valid_shape=request["valid_shape"],
                offset=request["offset"], dtype=request["dtype"],
                partition_spec=spec, basis=pack_basis, pack_kind=pack_kind))
        else:
            value = io.read_slab(request["name"], shape=request["shape"],
                                 valid_shape=request["valid_shape"],
                                 offset=request["offset"], dtype=request["dtype"],
                                 partition_spec=spec)
            packed.append(pack(value))
            del value
        retained += output
    return assemble(packed)


def read_line_panel_round(io, q_span=None, *, meta, header, family, samples, cross=False,
                          q_ids=None, partition_spec=None):
    """Every listed line sample's panels in ONE collective read."""
    samples = [int(s) for s in samples]
    if not samples:
        return {}
    planned = [_line_panel_plan(io, q_span, meta=meta, header=header, family=family,
                                sample=sid, cross=cross, q_ids=q_ids,
                                partition_spec=partition_spec) for sid in samples]
    ledger = planned[0][0]
    entries = [entry for _, entry in planned]
    out = _execute_bank_multi(io, ledger, entries, f"read_{entries[0][0]}..{entries[-1][0]}")
    return dict(zip(samples, out))


def _export_spatial_header(path, source_wfn, meta, *, kind, source):
    """Append small BGW/centroid metadata to a collectively created export.

    As for zeta_q.h5, SlabIO has already created the inode with the MPI-IO
    striping policy. Serial metadata appends never create or replace it.
    """
    from file_io.mf_header import copy_mf_header
    from file_io.centroids import rows_to_frac
    from file_io.isdf_header import off_box_lattice, write_centroid_coordinates

    def append():
        copy_mf_header(source_wfn, path, dst_mode="a")
        with open_h5_settled(path, "a") as f:
            group = f.create_group(kind + "_header")
            indices = np.asarray(meta.mu_basis.canonical_indices, np.int32)
            lattice = meta.mu_basis.lattice
            write_centroid_coordinates(
                group, indices, rows_to_frac(indices, lattice),
                off_box_lattice(lattice, meta.fft_grid))
            group.create_dataset("source_store", data=np.bytes_(str(source)))
            group.create_dataset("q_order", data=np.bytes_("canonical raw irreducible parents"))
            if kind == "poles":
                # b is the factorised plasmon-pole residue, B=b b†;
                # Lambda is the Omega² analogue. No causal tau weight enters b.
                f["b"] = f["factor"]  # HDF5 hard link: one payload, v1 readers unchanged.
                group.create_dataset("representation", data=np.bytes_(
                    "Wc(z)=b (z_Ry^2-Lambda_Ry2)^-1 b_dagger; "
                    "b[q,mu,spin,j], Lambda=poles2_ry2[q,j], active j<K[q]; "
                    "no tau weight, q weight or additional Coulomb factor"))
            else:
                group.create_dataset("representation", data=np.bytes_(
                    "physical Wc(q,z_i), s=z_Ry^2; fixed bank samples, not W+(tau); "
                    "Wc and dWc_ds[q,sample,mu,nu], M1 and M3[q,mu,nu]; "
                    "z_ry[role] and distinct_id[role] identify each sample"))
    rank0_transaction(path, stage="tangential.export_headers", write=append)


#: The exact export names one self-consistent map owns. Used twice and only
#: here: as the eligibility test for the export just written, and as the scan
#: pattern that releases its predecessors. A one-shot export ("oneshot_w.h5")
#: does not match, so it neither scans nor is scanned for.
_MANAGED_EXPORT = r"sc_[0-9]{4}_(?:poles|w)\.h5"


def _retain_current_map_exports(targets, *, run_dir, label, identity, mesh_xy,
                                print_fn):
    """Release earlier maps' exports once this map's are proven complete.

    An export is named for its map, so under self-consistency an N-map run
    would otherwise leave N full banks on disk -- a cost linear in maps. Only
    the exact managed names ``sc_NNNN_{poles,w}.h5`` are eligible, and only
    when the export just written is itself one of them, so a one-shot run
    scans nothing, unlinks nothing and takes no extra collective.

    Order is write, authenticate, then release: the current export is read
    back through the store's own commit and digest owners before anything is
    unlinked, so a predecessor is discarded only after its replacement exists
    and is complete. Scanning rather than unlinking only ``N-1`` also clears
    managed exports a longer earlier run left in the same scratch directory.
    This is ``gw.mpa.model.retain_iteration_artifacts``'s rule for the
    tangential exports, through the same removal owner.
    """
    import os
    import re
    from gw.qsgw_utils import remove_managed

    if not targets or not all(re.fullmatch(_MANAGED_EXPORT, path.name)
                              for path in targets.values()):
        return ()
    for kind, path in targets.items():
        if kind == "poles":
            validate_tangential_model(path, expected_identity=identity,
                                       mesh_xy=mesh_xy)
        else:
            validate_tangential_bank(path, expected_identity=identity,
                                      mesh_xy=mesh_xy, require_complete=True)
    root = os.path.abspath(os.fspath(run_dir))
    removed = remove_managed(
        root, _MANAGED_EXPORT,
        keep=[os.path.join(root, path.name) for path in targets.values()],
        barrier_tag=f"tangential_store.retain.{label}", print_fn=print_fn)
    if removed:
        print_fn(f"tangential exports: retained {label}; released "
                 + ", ".join(sorted(removed)))
    return tuple(sorted(removed))


def _export_is_current(path, *, identity, digest, kind="poles", recipe=None):
    """Whether an existing export was written from THIS model.

    Metadata only, and bounded: runs on rank 0 via :func:`rank0_read` so
    every rank takes the exact same branch even under Lustre metadata latency.
    For ``kind="poles"``, requires ``header.get("finalized")`` and a non-empty
    set of construction receipts matching ``{digest}``.  For ``kind="w"``,
    requires ``header.get("complete")`` and matching identity and recipe.
    """
    def _check():
        try:
            header = _read_header(path)
        except (OSError, ValueError, KeyError):
            return False
        if _json(header.get("identity")) != _json(dict(identity)):
            return False
        if kind == "w":
            if not bool(header.get("complete")):
                return False
            if recipe is not None and _json(header.get("recipe")) != _json(recipe):
                return False
            return True
        if not bool(header.get("finalized")):
            return False
        stamped = {
            row.get("receipt", {}).get("source_model_digest")
            for row in header.get("construction_receipts", ())
        }
        return bool(stamped) and stamped == {digest}

    return bool(rank0_read(path, stage=f"tangential_export_current.{kind}", read=_check))


def export_tangential_outputs(handle, *, meta, config, mesh_xy, source_wfn,
                               run_dir, label, tables, print_fn):
    """Export current-map poles and/or fixed W samples through their writers.

    Large arrays stay XY tiled. The copy loop holds one parent (and one
    frequency for W) at a time; authentication uses the existing bounded
    parent/column panels and exchanges only row hashes. Existing packing, admission, commit and digest owners
    are reused; the source stores are immutable, including on restart.
    The bank export retains its derivative and moment companions so it is
    readable by the existing bank reader. No screening or pole fit is rerun.
    A managed self-consistent export releases its predecessors once it is
    itself authenticated (:func:`_retain_current_map_exports`), so the
    retained set is one map, not one per map; a one-shot export is untouched.

    ``write_poles`` is the production export. ``config.debug.write_w`` is a
    DEBUG dump of the whole frequency sample bank and is not needed for BSE:
    the exported model evaluates as ``Wc(s) = b (s - Lambda)^-1 b^dagger``
    with ``s = z^2``, so ``Wc(omega=0) = -b Lambda^-1 b^dagger`` exactly from
    ``(b, Lambda)``, and the bank itself carries no ``omega = 0`` sample.
    Both kinds go through the same managed retention above, so a debug bank
    under self-consistency is also bounded to one map.
    """
    source = Path(handle["path"])
    if source_wfn is None:
        _refuse("export requires the source WFN path for verbatim mf_header")
    ledger = _capacity(meta)
    model = validate_tangential_model(source, expected_identity=handle["identity"],
        mesh_xy=mesh_xy, capacity=ledger)
    if model["digest"] != handle["digest"]:
        _refuse("export handle differs from current model")
    basis = meta.mu_basis
    outputs = {}
    targets = {kind: Path(run_dir) / f"{label}_{kind}.h5" for kind, enabled in
               (("poles", config.write_poles), ("w", config.debug.write_w)) if enabled}
    # A RESTART MUST NOT RE-EXPORT OVER ITS OWN EXPORT.  The export is
    # written only once a map is complete, so a committed file on disk is a
    # finished export; a restart that rebuilds nothing has nothing new to
    # write, and rewriting it would cost a full bank (20.9 GB on the Na
    # reference) to reproduce bytes that are already there.  Skipping is a
    # receipt line, not silence, and the question is answered from the
    # export's own stamped provenance rather than by re-reading tensors --
    # a full re-validation is exactly the work a restart exists to avoid.
    # Anything else keeping that name still refuses: the overwrite guard is
    # what protects a one-shot run from a second map writing over it.
    # ``pending`` is what still has to be WRITTEN; ``targets`` stays whole,
    # because it is also this map's keep-set for retention below and a
    # retained export must not be released as if it belonged to an earlier map.
    from file_io.commit_state import agreed_path_exists

    pending = dict(targets)
    for kind, path in targets.items():
        if not agreed_path_exists(path, mesh=mesh_xy):
            continue
        if not _export_is_current(
            path, identity=handle["identity"], digest=handle["digest"],
            kind=kind, recipe=model.get("recipe"),
        ):
            _refuse(f"export already exists: {path}; use a fresh output directory")
        del pending[kind]
        outputs[kind] = dict(path=str(path), status="retained", reason=(
            "export already written from this model identity and digest; "
            "restart rewrote nothing"))
        print_fn(f"tangential export: {kind} at {path} was written from this "
                 "model; retained, not rewritten")
    bank_source = source.parent / "bank.h5"
    if "w" in pending:
        if not agreed_path_exists(bank_source, is_file=True, mesh=mesh_xy):
            _refuse(f"write_w needs the current-map bank {bank_source}; "
                    "a model-only restart cannot supply frequency samples")
        bank_header = validate_tangential_bank(bank_source,
            expected_identity=handle["identity"], mesh_xy=mesh_xy, require_complete=True)
    if "poles" in pending:
        path = pending["poles"]
        spec = P(None, "x", None, "y")
        shape = mesh_divisible_shape((1, basis.n_canonical, 1, model["Kmax"]), mesh_xy, spec)
        arg, output, temp = _conversion_bytes(basis, shape, spec, unpack=False)
        previous = ledger.live_stages
        with SlabIO(source, mode="r", mesh=mesh_xy) as io:
            for q, count in enumerate(model["K"]):
                row = _admit(ledger, "export_poles", arg + output + 24*shape[-1], temp,
                             device_panel=max(arg, 8*shape[-1]), native_host=True)
                ledger.live_stages = (*previous, row["stage"])
                try:
                    canonical = (io.read_slab("factor", shape=shape,
                        offset=(q, 0, 0, 0), partition_spec=spec) if model["Kmax"] else
                        _zeros(mesh_xy, spec, tuple(shape)))
                    b = basis.pack_axis(canonical, 1, spec=spec)
                    poles_h = (np.asarray(io.read_slab("poles2_ry2", shape=(1, shape[-1]),
                        offset=(q, 0), partition_spec=P(), as_numpy=True), dtype=np.float64)
                        if model["Kmax"] else np.ones((1, 0), np.float64))
                    poles = device_put_process_local(
                        _live_poles_host(poles_h, np.asarray([count], np.int64)),
                        NamedSharding(mesh_xy, P()))
                    write_tangential_model(path, b, poles, np.asarray([count], np.int64),
                        q_span=(q, q+1), meta=meta, tables=tables,
                        recipe=model["recipe"], receipts=dict(identity=handle["identity"],
                            source_model_digest=model["digest"], source_store=str(source)),
                        ordered=bool(model.get("ordered", False)))
                    del canonical, b, poles
                finally:
                    ledger.live_stages = previous
        _export_spatial_header(path, source_wfn, meta, kind="poles", source=source)
        outputs["poles"] = dict(path=str(path), payload_bytes=model["compact_payload_bytes"])
    if "w" in pending:
        path = pending["w"]
        output_header = initialize_tangential_bank(path, meta=meta, tables=tables,
            recipe=bank_header["recipe"], identity=handle["identity"], mesh_xy=mesh_xy)
        if bank_header.get("held_samples_omitted"):
            output_header["held_samples_omitted"] = True
        if "conjugate_direction" in (bank_header.get("line_panels") or {}):
            output_header["line_panels"]["conjugate_direction"] = bank_header["line_panels"]["conjugate_direction"]
        if "conj_q_mask" in (bank_header.get("line_panels") or {}):
            output_header["line_panels"]["conj_q_mask"] = list(bank_header["line_panels"]["conj_q_mask"])
        if "conj_q_mask_by_sample" in (bank_header.get("line_panels") or {}):
            output_header["line_panels"]["conj_q_mask_by_sample"] = {
                str(k): [bool(v) for v in m]
                for k, m in bank_header["line_panels"]["conj_q_mask_by_sample"].items()
            }
        previous = ledger.live_stages
        with SlabIO(bank_source, mode="r", mesh=mesh_xy) as io, \
                SlabIO(path, mode="a", mesh=mesh_xy) as output_io:
            p0, p1 = _panel_span(bank_header)
            skip_held = (set(int(h) for h in _bank_plan(bank_header["bank_sample_plan"])["held_ids"])
                         if bank_header.get("held_samples_omitted") else set())
            dense = [i for i in range(bank_header["bank_shape"]["nsample"])
                     if not p0 <= i < p1 and i not in skip_held]
            for q in range(bank_header["bank_shape"]["nq"]):
                for field in _bank_sample_fields(bank_header) + _bank_moment_fields(bank_header):
                    sample = _sample_field(bank_header, field) is not None
                    for i in (dense if sample else (None,)):
                        span = (i, i+1) if sample else None
                        values = read_tangential_bank(io, (q, q+1), meta=meta,
                            header=bank_header, sample_span=span, fields=(field,))
                        value = values[field]
                        spec = P(None, None, "x", "y") if sample else P(None, "x", "y")
                        row = _admit(ledger, "export_w_live",
                            _local_bytes(value.shape, value.dtype, mesh_xy, spec))
                        ledger.live_stages = (*previous, row["stage"])
                        try:
                            prepared = _prepare_bank_write(output_header,
                                q_span=(q, q+1), sample_span=span, meta=meta,
                                mesh_xy=mesh_xy, **values)
                            _write_bank_payload(output_io, output_header, meta, prepared)
                            del prepared
                            del values, value
                        finally:
                            ledger.live_stages = previous
                # A line sample is exported as stored: its directions and actions.
                for i in range(p0, p1):
                    panels = {family: read_line_panels(io, (q, q+1), meta=meta, header=bank_header,
                                                       family=family, sample=i)
                              for family in bank_header["line_panels"]["rows"]}
                    row = _admit(ledger, "export_w_live", sum(
                        _local_bytes(v.shape, v.dtype, mesh_xy, P(None, None, "x", "y"))
                        for v, _ in panels.values()))
                    ledger.live_stages = (*previous, row["stage"])
                    try:
                        prepared = _prepare_bank_write(output_header, q_span=(q, q+1), meta=meta,
                            mesh_xy=mesh_xy, line=dict(sample=i,
                                panels={f: v for f, (v, _) in panels.items()},
                                counts={f: c for f, (_, c) in panels.items()}))
                        _write_bank_payload(output_io, output_header, meta, prepared)
                        del prepared, panels
                    finally:
                        ledger.live_stages = previous
            _write_bank_masks(output_io, output_header)
        _complete_bank(path, output_header)
        _export_spatial_header(path, source_wfn, meta, kind="w", source=bank_source)
        outputs["w"] = dict(path=str(path), payload_bytes=bank_header["payload_bytes"])
    for kind, receipt in outputs.items():
        size = receipt.get("payload_bytes")
        print_fn(f"write_{kind}: {receipt['path']}; "
                 + (f"payload={size} bytes" if size is not None
                    else f"status={receipt['status']}"))
    _retain_current_map_exports(targets, run_dir=run_dir, label=label,
        identity=handle["identity"], mesh_xy=mesh_xy, print_fn=print_fn)
    return outputs
