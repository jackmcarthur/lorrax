"""Checkpoints of sharded cubes plus a small host record, read back by authenticated identity.

Three owners use it. ``gw.sigma_dispatch`` keeps a one-shot tangential Σ sweep
between the τ sweep and finalize: on shell (the default) its pair and slots,
``tmp/sigma_checkpoint_oneshot_on_shell.h5``, and on the omega grid
(``sigma_omega_grid_debug``) its cubes, ``tmp/sigma_checkpoint_oneshot.h5``.
A rerun with ``restart = true`` whose state authenticates goes straight to
finalize.  The SC loop (``gw.sc_iteration``) keeps its Anderson window and
carry beside each warm seed, ``sc_seed/sc_checkpoint.h5`` (``SC_SCHEMA``), so a
fresh process continues the trajectory (docs/self_consistency.md §8).  The
contour-deformation route (``gw.cd.sigma.CdCheckpoint``) keeps its replicated
accumulators after every chunk as ``state`` (``CD_SCHEMA``, no cubes), so
``cd_checkpoint = resume`` continues after the last completed chunk; rank 0
writes that file alone with serial h5py (:func:`write_state_checkpoint`).

The cubes go through SlabIO from their own shards: no gather, no copy. The
host record (JSON) and, for the SC loop, one ``state`` blob are written by
rank 0 after the cubes, and the ``commit`` attribute, the record's digest, is
written last; the file is built as a private sibling and published by
``os.replace``, so a kill mid-write leaves the previous checkpoint. The blob
is a pickle of plain Python and numpy containers only (dict, list, tuple,
str, numbers, None, ndarray); :func:`_plain_loads` refuses any other class,
and the writer round-trips it through that loader before publishing.
"""
from __future__ import annotations

import hashlib
import io
import json
import pickle
import time
from pathlib import Path

import numpy as np
from .commit_state import open_h5_settled, prestripe_new_file

SCHEMA = "sigma-sweep-checkpoint-v1"
SC_SCHEMA = "sc-anderson-checkpoint-v1"
#: The CD route's per-chunk accumulator checkpoint (``gw.cd.sigma.CdCheckpoint``): no cubes, the
#: replicated accumulators as the ``state`` blob.
CD_SCHEMA = "cd-accumulator-checkpoint-v1"
#: Staging files older than this process's first checkpoint use are orphans.
_STARTED = time.time()
CUBES = ("body", "unextrap", "odd")
#: Measured SlabIO write rate of a swept cube, one node at P4 (Na 8^3, 61.4 GB
#: in 47.7 s); more ranks write faster, so this predicts long.
WRITE_BYTES_PER_S = 1.3e9
#: The checkpoint is written only when the sweep it protects took at least
#: this many times its predicted write.
PAYOFF = 5.0


def checkpoint_pays(cubes, sweep_seconds):
    """Return (write?, predicted write seconds) for these cubes."""
    nbytes = sum(int(np.prod(c.shape)) * np.dtype(c.dtype).itemsize
                 for c in cubes.values() if c is not None)
    predicted = nbytes / WRITE_BYTES_PER_S
    return sweep_seconds >= PAYOFF * predicted, predicted


def _encode(value):
    # Floats go through repr, which round-trips float64 exactly.
    if isinstance(value, np.ndarray):
        if np.iscomplexobj(value):
            return {"__nd__": value.real.tolist(), "__im__": value.imag.tolist(),
                    "dtype": str(value.dtype), "shape": list(value.shape)}
        return {"__nd__": value.tolist(), "dtype": str(value.dtype),
                "shape": list(value.shape)}
    if isinstance(value, (complex, np.complexfloating)):
        return {"__c__": [float(value.real), float(value.imag)]}
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def _decode(value):
    if isinstance(value, dict):
        if "__nd__" in value:
            real = np.asarray(value["__nd__"])
            if "__im__" in value:
                real = real + 1j * np.asarray(value["__im__"])
            return real.astype(value["dtype"]).reshape(value["shape"])
        if "__c__" in value:
            return complex(*value["__c__"])
        return {k: _decode(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_decode(v) for v in value]
    return value


def _json(value):
    return json.dumps(value, default=_encode, sort_keys=True, allow_nan=False)


def sweep_identity(**parts):
    """One digest of everything the swept state depends on.

    Arrays enter by dtype, shape and bytes; everything else by canonical JSON.
    """
    digest = hashlib.sha256()
    for key in sorted(parts):
        value = parts[key]
        digest.update(key.encode())
        if isinstance(value, np.ndarray):
            value = np.ascontiguousarray(value)
            digest.update(f"{value.dtype}{value.shape}".encode())
            digest.update(value.tobytes())
        else:
            # Identity only: an option without a JSON form (an enum) enters by repr.
            digest.update(json.dumps(value, sort_keys=True, allow_nan=False, default=lambda v: (
                _encode(v) if isinstance(v, (np.ndarray, np.generic, complex)) else repr(v))
            ).encode())
    return digest.hexdigest()


def _spec(cube):
    from jax.sharding import NamedSharding
    sharding = getattr(cube, "sharding", None)
    if not isinstance(sharding, NamedSharding):
        return None
    return [list(a) if isinstance(a, tuple) else a for a in sharding.spec]


def checkpointable(cubes):
    """True when every present cube is a NamedSharding jax array."""
    return all(cube is None or _spec(cube) is not None for cube in cubes.values())


#: The classes a pickle of plain containers and numpy arrays names (numpy 1
#: and 2 module paths); :class:`_PlainLoader` refuses every other one.
_PLAIN_CLASSES = frozenset({
    ("builtins", "complex"), ("numpy", "dtype"), ("numpy", "ndarray"),
    *((f"numpy.{core}.{mod}", name) for core in ("core", "_core")
      for mod, name in (("multiarray", "_reconstruct"), ("multiarray", "scalar"),
                        ("numeric", "_frombuffer")))})


class _PlainLoader(pickle.Unpickler):
    """Unpickle plain containers and numpy arrays; refuse every other class."""

    def find_class(self, module, name):
        if (module, name) in _PLAIN_CLASSES:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(
            f"checkpoint state holds {module}.{name}; only plain containers "
            "and numpy arrays are stored")


def _plain_loads(data):
    return _PlainLoader(io.BytesIO(data)).load()


#: Cube digest mode written by the in-flight tile-ordered SHA-256 path.
#: Older checkpoints without this field use the legacy leading-axis slice digest.
DIGEST_MODE_TILE = "tile_sha256_v2"


def _shard_bounds(index, shape):
    """Integer ``((lo, hi), ...)`` bounds for one JAX shard index."""
    return tuple(
        (0 if sl.start is None else int(sl.start),
         int(shape[ax]) if sl.stop is None else int(sl.stop))
        for ax, sl in enumerate(index)
    )


def _clip_bounds(bounds, logical_shape):
    """Clip global shard ``bounds`` to ``logical_shape``; return ``(clipped, local_slice)`` or ``None``."""
    clipped = []
    local_slices = []
    for (lo, hi), lim in zip(bounds, logical_shape):
        hi_c = min(int(hi), int(lim))
        if hi_c <= int(lo):
            return None
        clipped.append((int(lo), hi_c))
        local_slices.append(slice(0, hi_c - int(lo)))
    return tuple(clipped), tuple(local_slices)


def _hash_tile_bytes(name, shape, dtype, bounds, data) -> int:
    """Deterministic 256-bit SHA-256 integer digest of one canonical cube tile.

    Streams directly from C-contiguous host memory via ``memoryview`` (zero
    copy when already contiguous, bounded slice-by-slice copy otherwise) so
    in-flight device-shard hashing and serial-h5py hyperslab readback produce
    bit-for-bit identical digests.
    """
    shape_t = tuple(int(s) for s in shape)
    dt = np.dtype(dtype)
    bounds_t = tuple((int(a), int(b)) for a, b in bounds)
    digest = hashlib.sha256(f"{name}|{dt.str}|{shape_t}|{bounds_t}".encode())
    arr = np.asarray(data, dtype=dt)
    if arr.ndim == 0:
        digest.update(np.ascontiguousarray(arr).tobytes())
    elif arr.flags.c_contiguous:
        digest.update(memoryview(arr).cast("B"))
    else:
        for i in range(arr.shape[0]):
            digest.update(np.ascontiguousarray(arr[i]))
    return int.from_bytes(digest.digest(), "big")


def _canonical_cube_tiles(cube, mesh, logical_shape=None):
    """Return ``(sorted_clipped_tiles, owner_by_raw_bounds)`` for one sharded cube.

    Every unique shard box is assigned to its first owner in ``mesh.devices``
    order (identical on every rank), so replicated axes are deduplicated once
    and every element of ``logical_shape`` is hashed exactly once across ranks.
    """
    target_shape = tuple(
        int(s) for s in (cube.shape if logical_shape is None else logical_shape))
    dev_map = cube.sharding.devices_indices_map(cube.shape)
    owner_by_raw = {}
    clipped_tiles = []
    for dev in mesh.devices.ravel():
        raw_bounds = _shard_bounds(dev_map[dev], cube.shape)
        if raw_bounds in owner_by_raw:
            continue
        owner_by_raw[raw_bounds] = dev
        if target_shape == tuple(int(s) for s in cube.shape):
            clipped_tiles.append(raw_bounds)
        else:
            clipped = _clip_bounds(raw_bounds, target_shape)
            if clipped is not None:
                clipped_tiles.append(clipped[0])
    clipped_tiles.sort()
    return clipped_tiles, owner_by_raw


def _cubes_digest_in_flight(present, *, mesh, path, stage, logical_shapes=None):
    """Compute the cube SHA-256 digest in-flight from local shards (collective, 0 disk reads).

    Each rank hashes only the canonical shard bytes it already owns locally
    (deduplicating replicated axes identically across all ranks) and combines
    its 32-byte XOR accumulator via ``xor_to_all``.  Returns
    ``(hex_digest, tile_map)`` where ``tile_map`` records the canonical tile
    bounds so a disk verifier (:func:`_cubes_digest`) or a reader on another
    mesh computes the exact same bit-for-bit digest.
    """
    from common.collectives import agree_io_error, xor_to_all

    local, error = 0, None
    tile_map = {}
    try:
        for name in sorted(present):
            cube = present[name]
            target_shape = tuple(
                int(s) for s in (
                    cube.shape if logical_shapes is None else logical_shapes[name]))
            tiles, owner_by_raw = _canonical_cube_tiles(
                cube, mesh, logical_shape=target_shape)
            tile_map[name] = [[list(pair) for pair in b] for b in tiles]
            full_match = (target_shape == tuple(int(s) for s in cube.shape))
            for shard in cube.addressable_shards:
                raw_bounds = _shard_bounds(shard.index, cube.shape)
                if owner_by_raw.get(raw_bounds) != shard.device:
                    continue
                if full_match:
                    bounds = raw_bounds
                    data = np.asarray(shard.data)
                else:
                    clipped = _clip_bounds(raw_bounds, target_shape)
                    if clipped is None:
                        continue
                    bounds, local_sl = clipped
                    data = np.asarray(shard.data)[local_sl]
                local ^= _hash_tile_bytes(
                    name, target_shape, cube.dtype, bounds, data)
    except (OSError, KeyError, ValueError, RuntimeError) as exc:
        error = exc
    agree_io_error(error, path=path, stage=stage)
    return xor_to_all(local.to_bytes(32, "big"), path=path, stage=stage).hex(), tile_map


def _cubes_digest(path, names, *, stage, digest_tiles=None):
    """One digest of the stored cube bytes, taken by every rank from disk (collective).

    When ``digest_tiles`` is supplied (``DIGEST_MODE_TILE`` checkpoints), each
    recorded tile box is read by rank ``t % P`` and hashed identically to
    :func:`_cubes_digest_in_flight`, giving a bit-for-bit match at any ``P``.
    Without ``digest_tiles`` (legacy v1 checkpoints), leading-axis slice ``t``
    of the sorted cubes is hashed by rank ``t % P`` and combined by XOR.
    """
    from common.collectives import agree_io_error, process_count, process_rank, xor_to_all

    rank, size, local, error = process_rank(), process_count(), 0, None
    try:
        with open_h5_settled(path, "r") as f:
            t = 0
            if digest_tiles is not None:
                for name in sorted(names):
                    ds = f[name]
                    for raw_bounds in digest_tiles[name]:
                        if t % size == rank:
                            bounds = tuple((int(a), int(b)) for a, b in raw_bounds)
                            slab = (ds[()] if not bounds
                                    else ds[tuple(slice(a, b) for a, b in bounds)])
                            local ^= _hash_tile_bytes(
                                name, ds.shape, ds.dtype, bounds, slab)
                        t += 1
            else:
                for name in sorted(names):
                    ds = f[name]
                    head = f"{name}{ds.dtype}{ds.shape}".encode()
                    for i in range(ds.shape[0]):
                        if t % size == rank:
                            digest = hashlib.sha256(head + f"[{i}]".encode())
                            digest.update(np.ascontiguousarray(ds[i]))
                            local ^= int.from_bytes(digest.digest(), "big")
                        t += 1
    except (OSError, KeyError, ValueError) as exc:
        error = exc
    agree_io_error(error, path=path, stage=stage)
    return xor_to_all(local.to_bytes(32, "big"), path=path, stage=stage).hex()


def write_sigma_checkpoint(path, *, identity, cubes, mesh, host=None,
                           schema=SCHEMA, state=None):
    """Write the cubes, host record and optional ``state`` collectively.

    Every rank writes its cube shards via ``SlabIO`` and computes the cube
    SHA-256 digest in-flight from its canonical local shards
    (:func:`_cubes_digest_in_flight`) with zero post-write disk readback;
    rank 0 then adds the record (cube and state digests) and the commit, and
    the file is published atomically (``collective_atomic_file_transaction``).
    ``state`` is pickled on rank 0 (plain containers only, round-tripped
    through :func:`_plain_loads`). Staging files a dead process left beside
    ``path`` are removed. Returns (bytes, seconds).
    """
    from common.collectives import collective_atomic_file_transaction, process_rank
    from .slab_io import SlabIO

    started = time.monotonic()
    present = {name: cube for name, cube in cubes.items() if cube is not None}
    sizes = [0]

    def write(staging):
        expected_bytes = sum(
            int(np.prod(cube.shape)) * int(np.dtype(cube.dtype).itemsize)
            for cube in present.values()
        )
        with SlabIO(str(staging), mode="w", mesh=mesh, expected_bytes=expected_bytes) as io:
            # Batch dataset creation ahead of slab writes so SlabIO queues all
            # writes asynchronously without draining between datasets.
            for name, cube in present.items():
                io.create_dataset(name, shape=tuple(cube.shape), dtype=cube.dtype)
            for name, cube in present.items():
                io.write_slab(name, cube)
            # Compute deterministic tile-ordered SHA-256 in-flight while the
            # async SlabIO writer thread flushes bytes to disk (0 disk readback).
            digest, tile_map = _cubes_digest_in_flight(
                present, mesh=mesh, path=staging, stage="checkpoint.digest")
        if process_rank() != 0:
            return
        for orphan in Path(staging).parent.glob(f".{Path(path).name}.*.tmp"):
            if orphan != Path(staging) and orphan.stat().st_mtime < _STARTED:
                orphan.unlink(missing_ok=True)
        blob = None
        if state is not None:
            blob = pickle.dumps(state, protocol=pickle.HIGHEST_PROTOCOL)
            _plain_loads(blob)
            sizes[0] = len(blob)
        with open_h5_settled(staging, "a") as f:
            record = dict(
                schema=schema, identity=identity,
                cubes={name: dict(shape=list(cube.shape), dtype=str(cube.dtype),
                                  spec=_spec(cube)) for name, cube in present.items()},
                host=host, cubes_digest=digest,
                cubes_digest_mode=DIGEST_MODE_TILE,
                cubes_digest_tiles=tile_map,
                state_sha256=None if blob is None else hashlib.sha256(blob).hexdigest())
            text = _json(record)
            if blob is not None:
                f.create_dataset("state", data=np.frombuffer(blob, np.uint8))
            f.create_dataset("record", data=np.bytes_(text))
            f.attrs["commit"] = hashlib.sha256(text.encode()).hexdigest()

    def validate(staging):
        with open_h5_settled(staging, "r") as f:
            text = f["record"][()]
            if hashlib.sha256(bytes(text)).hexdigest() != str(f.attrs["commit"]):
                raise ValueError("checkpoint record does not match its commit")

    collective_atomic_file_transaction(path, stage="checkpoint.write", write=write,
                                       validate_file=validate)
    nbytes = sum(int(np.prod(c.shape)) * np.dtype(c.dtype).itemsize for c in present.values())
    return nbytes + sizes[0], time.monotonic() - started


#: ``cubes_digest`` of a checkpoint with no cubes: :func:`_cubes_digest` over no names XORs nothing.
NO_CUBES_DIGEST = "0" * 64


def write_state_checkpoint(path, *, identity, schema, state, host=None):
    """Write a checkpoint with no cubes (``CD_SCHEMA``): rank 0 alone, serial h5py, published by ``os.replace``.

    The file is the one :func:`write_sigma_checkpoint` writes with ``cubes={}`` (record with ``cubes = {}``
    and ``cubes_digest`` = :data:`NO_CUBES_DIGEST`, ``state`` blob, ``commit`` attribute last), so
    :func:`read_sigma_checkpoint` authenticates it unchanged.  There is no SlabIO and no collective
    parallel-HDF5 open: the CD accumulators are replicated, so rank 0 holds the state whole, and the
    collective open of the staging file hung ~15 min on Lustre (ZnO CD J3 leg).  ``state`` is a plain
    container or a callable returning one; a callable is evaluated on rank 0 only, inside the transaction, so
    its failure reaches every rank (``common.collectives.rank0_transaction``).  Every rank calls this.
    Returns (state bytes on rank 0, else 0; seconds).
    """
    import os

    import h5py
    from common.collectives import process_rank, rank0_transaction

    started = time.monotonic()
    path = Path(path)
    sizes = [0]

    def write():
        path.parent.mkdir(parents=True, exist_ok=True)
        for orphan in path.parent.glob(f".{path.name}.*.tmp"):
            if orphan.stat().st_mtime < _STARTED:
                orphan.unlink(missing_ok=True)
        blob = pickle.dumps(state() if callable(state) else state, protocol=pickle.HIGHEST_PROTOCOL)
        _plain_loads(blob)
        sizes[0] = len(blob)
        record = dict(schema=schema, identity=identity, cubes={}, host=host, cubes_digest=NO_CUBES_DIGEST,
                      state_sha256=hashlib.sha256(blob).hexdigest())
        text = _json(record)
        staging = path.parent / f".{path.name}.{os.getpid()}.tmp"
        try:
            prestripe_new_file(staging, expected_bytes=len(blob))
            with h5py.File(staging, "w") as f:
                f.create_dataset("state", data=np.frombuffer(blob, np.uint8))
                f.create_dataset("record", data=np.bytes_(text))
                f.attrs["commit"] = hashlib.sha256(text.encode()).hexdigest()
            with open_h5_settled(staging, "r") as f:
                if hashlib.sha256(bytes(f["record"][()])).hexdigest() != str(f.attrs["commit"]):
                    raise ValueError("checkpoint record does not match its commit")
            os.replace(staging, path)
        finally:
            staging.unlink(missing_ok=True)

    rank0_transaction(path, stage="checkpoint.state_write", write=write)
    return (sizes[0] if process_rank() == 0 else 0), time.monotonic() - started


def discard_sigma_checkpoint(path):
    """Remove a checkpoint (collective; rank 0 unlinks)."""
    from common.collectives import rank0_transaction
    path = Path(path)
    rank0_transaction(path, stage="sigma_checkpoint.discard",
                      write=lambda: path.unlink(missing_ok=True))


def _read_checkpoint_cubes_from_record(path, *, record, mesh):
    """Read every recorded cube through SlabIO using an already-authenticated record."""
    from jax.sharding import PartitionSpec as P
    from .slab_io import SlabIO

    cubes_out = dict.fromkeys(CUBES) if record["schema"] == SCHEMA else {}
    if not record["cubes"]:
        return cubes_out
    with SlabIO(str(path), mode="r", mesh=mesh) as io:
        for name, meta in record["cubes"].items():
            spec = P(*[tuple(a) if isinstance(a, list) else a for a in meta["spec"]])
            cubes_out[name] = io.read_slab(
                name, dtype=np.dtype(meta["dtype"]), mesh=mesh,
                partition_spec=spec)
    return cubes_out


def read_sigma_checkpoint(path, *, identity, mesh, print_fn=print,
                          schema=SCHEMA, discard=True, cubes=True):
    """Return ``(cubes, host, state, commit)`` for an authenticated
    checkpoint, else ``(None, reason)``.

    Rank 0 authenticates the commit, identity, record and optional state blob
    in ONE serial open and broadcasts them to all ranks.  When ``cubes=True``
    on a tile-digested checkpoint matching the current mesh, the cubes are read
    ONCE through ``SlabIO`` and authenticated in-memory against
    ``record["cubes_digest"]`` with zero duplicate serial-h5py readback;
    cross-mesh resumes, ``cubes=False`` checks, and legacy v1 checkpoints
    authenticate through :func:`_cubes_digest`. A partial or foreign file is
    removed (``discard``) so the caller recomputes; with ``discard=False`` it
    is left in place and the reason names the identity fields that differ.
    """
    import base64
    from common.collectives import agree_io_error, rank0_read, rank0_transaction

    path = Path(path)
    # Rank 0 caches the already-read record + state blob from the single open
    # below so ``rank0_read`` broadcasts it without a second HDF5 open AND
    # without hitting ``rank0_transaction``'s 4096-byte control-value cap.
    rank0_payload = [None]

    def check_and_read():
        if not path.exists():
            return ["absent", None]
        try:
            # A short size view must not read as "partial": that would unlink it.
            with open_h5_settled(path, "r") as f:
                text = bytes(f["record"][()])
                commit = str(f.attrs["commit"])
                record = json.loads(text)
                got = record.get("identity")
                if (hashlib.sha256(text).hexdigest() != commit
                        or record.get("schema") != schema):
                    reason = "partial or other schema"
                elif got != identity:
                    reason = "identity differs" + (": " + ", ".join(sorted(
                        k for k in set(got) | set(identity) if got.get(k) != identity.get(k)))
                        if isinstance(got, dict) and isinstance(identity, dict) else "")
                elif "cubes_digest" not in record:
                    reason = "cube digest of an older format"
                else:
                    blob_b64 = None
                    if record.get("state_sha256") is not None:
                        blob = f["state"][()].tobytes()
                        blob_b64 = base64.b64encode(blob).decode("ascii")
                    rank0_payload[0] = dict(
                        text=text.decode("utf-8"),
                        state=blob_b64)
                    return ["match", commit]
        except (OSError, KeyError, ValueError):
            reason = "unreadable or partial"
        if discard:
            path.unlink()
            return [f"removed ({reason})", None]
        return [reason, None]

    verdict, commit = rank0_transaction(
        path, stage="checkpoint.check", write=check_and_read,
        return_value=True)
    if verdict.startswith("removed"):
        print_fn(f"WARNING checkpoint: {verdict} {path}; recomputing")
    if verdict != "match":
        return None, verdict

    record, state, error = None, None, None
    try:
        got = rank0_read(
            path, stage="checkpoint.record/read",
            read=lambda: rank0_payload[0])
        text_bytes = got["text"].encode("utf-8")
        if hashlib.sha256(text_bytes).hexdigest() != commit:
            raise ValueError("checkpoint record does not match its commit")
        record = json.loads(got["text"])
        if record.get("state_sha256") is not None:
            blob = base64.b64decode(got["state"])
            if hashlib.sha256(blob).hexdigest() != record["state_sha256"]:
                raise ValueError("checkpoint state digest differs from its record")
            state = _plain_loads(blob)
    except (OSError, KeyError, ValueError) as exc:
        error = exc
    agree_io_error(error, path=path, stage="checkpoint.record")

    digest_tiles = (record.get("cubes_digest_tiles")
                    if record.get("cubes_digest_mode") == DIGEST_MODE_TILE
                    else None)
    loaded_cubes = None
    digest = None

    if not record["cubes"]:
        digest = NO_CUBES_DIGEST
    elif cubes and digest_tiles is not None:
        # Read cubes ONCE via SlabIO and verify SHA-256 directly on the loaded
        # shards when tile geometry matches the current mesh (0 h5py readback).
        read_err = None
        try:
            loaded_cubes = _read_checkpoint_cubes_from_record(
                path, record=record, mesh=mesh)
        except (OSError, KeyError, ValueError, RuntimeError) as exc:
            read_err = exc
        try:
            agree_io_error(read_err, path=path, stage="checkpoint.cubes_read")
        except RuntimeError:
            loaded_cubes = None
            digest = None
        else:
            loaded_present = {
                name: loaded_cubes[name]
                for name in record["cubes"]
                if loaded_cubes.get(name) is not None
            }
            logical_shapes = {
                name: tuple(int(s) for s in meta["shape"])
                for name, meta in record["cubes"].items()
            }
            try:
                in_flight_digest, loaded_tiles = _cubes_digest_in_flight(
                    loaded_present, mesh=mesh, path=path,
                    stage="checkpoint.digest", logical_shapes=logical_shapes)
            except RuntimeError:
                in_flight_digest, loaded_tiles = None, None
            if loaded_tiles == digest_tiles:
                digest = in_flight_digest
            else:
                # Cross-mesh resume: tile partitioning differs from writer mesh, so
                # verify the recorded writer tile boxes against the closed file.
                try:
                    digest = _cubes_digest(
                        path, record["cubes"], stage="checkpoint.digest",
                        digest_tiles=digest_tiles)
                except RuntimeError:
                    digest = None
    else:
        try:
            digest = _cubes_digest(
                path, record["cubes"], stage="checkpoint.digest",
                digest_tiles=digest_tiles)
        except RuntimeError:                       # raised alike on every rank
            digest = None

    if digest != record["cubes_digest"]:
        loaded_cubes = None
        reason = "cube bytes differ from their digest"
        if discard:
            discard_sigma_checkpoint(path)
            print_fn(f"WARNING checkpoint: removed ({reason}) {path}; recomputing")
            return None, f"removed ({reason})"
        return None, reason
    host = _decode(record["host"])
    if not cubes:
        return {}, host, state, commit
    print_fn(f"checkpoint: authenticated {schema} state read from {path}")
    if loaded_cubes is None:
        loaded_cubes = _read_checkpoint_cubes_from_record(
            path, record=record, mesh=mesh)
    return loaded_cubes, host, state, commit


def read_checkpoint_cubes(path, *, commit, mesh):
    """Every cube of an authenticated checkpoint, at its recorded spec.

    ``shape=None`` lets SlabIO round the stored extent up to this mesh, so a
    reader on another mesh gets its own padded carrier (zero past the data).
    """
    from common.collectives import agree_io_error, rank0_read

    def read_text():
        with open_h5_settled(path, "r") as f:
            return bytes(f["record"][()]).decode("utf-8")

    error = None
    try:
        text = rank0_read(path, stage="checkpoint.cubes/read", read=read_text).encode("utf-8")
        if hashlib.sha256(text).hexdigest() != commit:
            raise ValueError("checkpoint changed after it was authenticated")
        record = json.loads(text)
    except (OSError, KeyError, ValueError) as exc:
        error = exc
    agree_io_error(error, path=path, stage="checkpoint.cubes")
    return _read_checkpoint_cubes_from_record(path, record=record, mesh=mesh)
