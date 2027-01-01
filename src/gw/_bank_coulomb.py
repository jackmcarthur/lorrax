"""Coulomb resource authentication, root algebra, staged roots, and multi-group root holder.

Extracted from :mod:`gw.response_bank` (strangler decomposition). Every public
and tested internal symbol is re-exported by :mod:`gw.response_bank`.
"""
from __future__ import annotations

from collections.abc import MutableMapping
from functools import lru_cache, partial
import hashlib
import itertools
import os
from pathlib import Path
import sys
import time
import weakref

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
import numpy as np

from common import q_store, stage_plan as _stage_plan_mod, timing


def _rb_attr(name: str, default=None):
    """Resolve ``name`` on ``gw.response_bank`` when loaded so monkeypatches take effect."""
    mod = sys.modules.get("gw.response_bank")
    return getattr(mod, name, default) if mod is not None else default


#: Bytes per digest chunk.  Each chunk is read and hashed by one process (round
#: robin), so a production resource (the Fe 20^3 V wedge, 54.6 GB) costs size / P
#: of reading per rank, not one rank reading all of it (~90 s at P64).
DIGEST_CHUNK_BYTES = 256 << 20

#: Whole n x n matrices a rank holds when it owns one parent of the dense
#: Dyson algebra: the operand rows (H, chi, dchi, Wc, dWc/ds) and the kernel's
#: working set (products, the LU factor and its inverse, W).
_WHOLE_PARENT_MATRICES = 13

_HASH_BY_GENERATION: dict = {}

#: Monotonic counter for bare-V operator tokens (never reuses Python object addresses).
_OPERATOR_TOKEN_SEQ = itertools.count(1)

#: Live ``_CoulombRootHolder`` instances; prevents ``_coulomb_batch`` eviction from
#: closing a ``VSource`` while an active holder pins it as ``_staged_source``.
_LIVE_ROOT_HOLDERS: weakref.WeakSet = weakref.WeakSet()

_DEAD_OP = object()


def _is_pinned_by_root_holder(item) -> bool:
    """True while any live ``_CoulombRootHolder`` pins ``item`` as its staged/face/span source."""
    if item is None:
        return False
    item_src = getattr(item, "source", None)
    for holder in list(_LIVE_ROOT_HOLDERS):
        span_spills = getattr(holder, "_held_span_spills", None)
        held_objs = (
            getattr(holder, "_staged_source", None),
            getattr(holder, "_face_spill", None),
            *(span_spills.values() if span_spills else ()),
        )
        for held_obj in held_objs:
            if held_obj is None:
                continue
            if held_obj is item or (item_src is not None and getattr(held_obj, "source", None) is item_src):
                return True
    return False


def _evict_roots_for_token(token, roots_d: dict | None = None) -> None:
    """Pop and release any unpinned ``_COULOMB_ROOTS`` entries owned by ``token``."""
    dicts = [_COULOMB_ROOTS]
    rb_roots = _rb_attr("_COULOMB_ROOTS", _COULOMB_ROOTS)
    if rb_roots is not _COULOMB_ROOTS:
        dicts.append(rb_roots)
    if roots_d is not None and all(d is not roots_d for d in dicts):
        dicts.append(roots_d)
    for d in dicts:
        for k in [k for k in list(d) if isinstance(k, tuple) and k and k[0] == token]:
            old = d.pop(k, None)
            if old is not None:
                for item in old[:2]:
                    if not _is_pinned_by_root_holder(item):
                        q_store.release_non_resident(item)


class _WeakOpEntry:
    """Weak-or-strong entry in ``_WeakOperatorRegistry`` with GC spill cleanup."""

    __slots__ = ("ref", "strong", "finalizer")

    def __init__(self, ref, strong, finalizer):
        self.ref = ref
        self.strong = strong
        self.finalizer = finalizer

    def get(self):
        if self.ref is not None:
            val = self.ref()
            return _DEAD_OP if val is None else val
        return self.strong


class _WeakOperatorRegistry(MutableMapping):
    """Dict-compatible bare-V operator registry bound to operator lifetime via weakrefs.

    Weakly tracks weakrefable operators (``VSource``, ``QHostSpill``, ``QDiskSpill``,
    ``jax.Array``, Python objects) and attaches ``weakref.finalize`` cleanup so GC
    automatically removes the operator token and releases unpinned ``_COULOMB_ROOTS``
    spills. Falls back cleanly for non-weakrefable objects (e.g. raw ``np.ndarray``).
    """

    def __init__(self) -> None:
        self._data: dict[object, _WeakOpEntry] = {}

    def _live_value(self, key):
        entry = self._data.get(key)
        if entry is None:
            return _DEAD_OP
        val = entry.get()
        if val is _DEAD_OP:
            self._data.pop(key, None)
            return _DEAD_OP
        return val

    def __getitem__(self, key):
        val = self._live_value(key)
        if val is _DEAD_OP:
            raise KeyError(key)
        return val

    def __setitem__(self, key, value) -> None:
        old = self._data.pop(key, None)
        if old is not None and old.finalizer is not None:
            old.finalizer.detach()
        box: list[_WeakOpEntry] = []

        def _on_gc(_key=key, _reg=self, _box=box):
            if _box and _reg._data.get(_key) is _box[0]:
                _reg._data.pop(_key, None)
            _evict_roots_for_token(_key)

        try:
            ref = weakref.ref(value)
            fin = weakref.finalize(value, _on_gc)
            entry = _WeakOpEntry(ref, None, fin)
        except TypeError:
            entry = _WeakOpEntry(None, value, None)
        box.append(entry)
        self._data[key] = entry

    def __delitem__(self, key) -> None:
        old = self._data.pop(key)
        if old.finalizer is not None:
            old.finalizer.detach()

    def __iter__(self):
        live = [k for k in list(self._data) if self._live_value(k) is not _DEAD_OP]
        return iter(live)

    def __len__(self) -> int:
        return sum(1 for _ in self)

    def clear(self) -> None:
        for entry in list(self._data.values()):
            if entry.finalizer is not None:
                entry.finalizer.detach()
        self._data.clear()

    def copy(self) -> dict:
        return {k: v for k, v in self.items()}


#: The bare-V operator(s) of this process, by monotonic lifetime-bound token.
_COULOMB_OPERATORS: MutableMapping = _WeakOperatorRegistry()

#: Weak-referenced operator digests keyed by ``id(values)`` with auto-eviction
#: callbacks so cached digests NEVER strongly pin GPU ``jax.Array``s or host buffers.
_OPERATOR_DIGESTS: dict = {}

#: V^(1/2), V^(-1/2) and support ranks of the run's bare Coulomb operator, per
#: requested q span.  Keyed by ``(token, span, n_packed, n_logical, basis, mesh)``.
_COULOMB_ROOTS: dict = {}

#: Packed photon V of the run's V file, held on the host as each process's
#: device shards (one ``common.collectives.HostSpill`` entry).
_PHOTON_V_HOST: dict = {}


class _WeakDigestEntry:
    """Weak-referenced cache entry for ``_OPERATOR_DIGESTS`` (zero GPU/Array retention)."""

    __slots__ = ("_ref", "digest")

    def __init__(self, ref, digest: str):
        self._ref = ref
        self.digest = digest

    def __getitem__(self, idx: int):
        if idx == 0:
            return self._ref()
        if idx == 1:
            return self.digest
        raise IndexError(idx)

    def __eq__(self, other):
        if isinstance(other, _WeakDigestEntry):
            return self._ref() is other._ref() and self.digest == other.digest
        return NotImplemented


def _cache_operator_digest(cache_dict: dict, values, digest: str) -> None:
    """Record ``digest`` under ``id(values)`` via a self-evicting weakref (never pins ``values``)."""
    obj_id = id(values)
    box: list[_WeakDigestEntry] = []

    def _evict(_ref, _k=obj_id, _d=cache_dict, _b=box):
        if _b and _d.get(_k) is _b[0]:
            _d.pop(_k, None)

    try:
        ref = weakref.ref(values, _evict)
    except TypeError:
        return
    entry = _WeakDigestEntry(ref, digest)
    box.append(entry)
    cache_dict[obj_id] = entry


def _chunk_digests(path, size, rank, world):
    """This process's rows of the per-chunk SHA256 table (other rows zero)."""
    from file_io.commit_state import file_chunk_digests

    return file_chunk_digests(
        path, size, rank, world,
        chunk_bytes=int(_rb_attr("DIGEST_CHUNK_BYTES", DIGEST_CHUNK_BYTES)),
    )


def resource_digest(path):
    """Content digest of one immutable resource, the same string on every rank."""
    from common.collectives import all_gather_processes, rank0_read

    path = Path(path)

    def _stat_head():
        stat = path.stat()
        generation = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
        return [int(stat.st_size), _HASH_BY_GENERATION.get(generation)]

    size, cached_hex = rank0_read(
        path, stage="response_bank.resource_digest_stat", read=_stat_head,
    )
    if cached_hex is not None:
        return str(cached_hex)
    size = int(size)
    size_bytes = size.to_bytes(8, "little")
    rows = _chunk_digests(str(path), size, int(jax.process_index()), int(jax.process_count()))
    rows = np.asarray(all_gather_processes(rows), dtype=np.uint8).max(axis=0)
    hexdigest = hashlib.sha256(rows.tobytes() + size_bytes).hexdigest()
    if jax.process_index() == 0:
        stat = path.stat()
        _HASH_BY_GENERATION[(stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)] = hexdigest
    return hexdigest


def authenticate_coulomb(bank_io, qids):
    """Authenticate the Coulomb resource against its fixed identity."""
    resource = bank_io["coulomb"]
    if resource["basis"] not in ("canonical", "photon") or not np.array_equal(
            resource["q_irr_full_idx"], qids):
        raise ValueError("GATE response_coulomb_identity: wrong basis/q order")
    if resource.get("resident"):
        from .v_q_bispinor import bispinor_v_source
        held = bispinor_v_source(resource["path"])
        if isinstance(held, str) or held.digest() != resource["sha256"]:
            raise ValueError("GATE response_coulomb_identity: the resident photon V is not "
                             "held or its content differs")
    elif resource.get("path") is None:
        ops = _rb_attr("_COULOMB_OPERATORS", _COULOMB_OPERATORS)
        op_dig = _rb_attr("operator_digest")
        values = ops.get(resource.get("operator"))
        present = values is not None
        if int(jax.process_count()) > 1:
            from common.collectives import all_gather_processes
            present = bool(np.all(np.asarray(
                all_gather_processes(np.asarray([1 if present else 0], dtype=np.int32)),
                dtype=np.int32,
            )))
        if not present or op_dig(values, None) != resource["sha256"]:
            raise ValueError("GATE response_coulomb_identity: the bare V operator is not "
                             "held or its values differ")
    elif _rb_attr("resource_digest", resource_digest)(resource["path"]) != resource["sha256"]:
        raise ValueError("GATE response_coulomb_identity: content hash differs")


def _operator_token(values):
    """Process-local monotonic identity of the bare V operator, bound to operator lifetime."""
    ops = _rb_attr("_COULOMB_OPERATORS", _COULOMB_OPERATORS)
    digs = _rb_attr("_OPERATOR_DIGESTS", _OPERATOR_DIGESTS)
    for existing_token, existing_val in list(ops.items()):
        if existing_val is values:
            return existing_token
    old_tokens = list(ops.keys())
    ops.clear()
    digs.clear()
    for old_tok in old_tokens:
        _evict_roots_for_token(old_tok)
    token = f"V#{next(_OPERATOR_TOKEN_SEQ)}"
    ops[token] = values
    return token


@lru_cache(maxsize=4)
def _operator_digest_program(mesh_xy, shape):
    """Two nonlinear uint64 word sums, indexed globally and reduced exactly."""
    from jax import shard_map
    from runtime.padding import padded_axis
    nq, n, m = shape
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    flat = None
    if n % px or m % py:
        flat = padded_axis(int(np.prod(shape)), mesh_xy, name="operator digest carrier",
                           spec=P(("x", "y")), axis=0)

    def mix(word):
        word = (word ^ (word >> 30)) * jnp.uint64(0xbf58476d1ce4e5b9)
        word = (word ^ (word >> 27)) * jnp.uint64(0x94d049bb133111eb)
        return word ^ (word >> 31)

    def local(v):
        if flat is not None:
            width = flat.carrier // (px * py)
            rank = jax.lax.axis_index("x") * py + jax.lax.axis_index("y")
            index = rank * width + jnp.arange(width, dtype=jnp.int64)
            v = jnp.take(v.reshape(-1), index, mode="fill", fill_value=0)
            g = 2 * index.astype(jnp.uint64)
        else:
            r0 = jax.lax.axis_index("x") * (n // px)
            c0 = jax.lax.axis_index("y") * (m // py)
            q = jnp.arange(v.shape[0], dtype=jnp.uint64)[:, None, None]
            r = (r0 + jnp.arange(v.shape[1])).astype(jnp.uint64)[None, :, None]
            c = (c0 + jnp.arange(v.shape[2])).astype(jnp.uint64)[None, None, :]
            g = 2 * ((q * jnp.uint64(n) + r) * jnp.uint64(m) + c)
        bits = jax.lax.bitcast_convert_type(jnp.stack([v.real, v.imag], -1), jnp.uint64)
        positions = g[..., None] + jnp.arange(2, dtype=jnp.uint64)
        words = bits ^ mix(positions + jnp.uint64(0x9e3779b97f4a7c15))
        valid = positions < 2 * int(np.prod(shape))
        first = jnp.sum(jnp.where(valid, mix(words), 0), dtype=jnp.uint64)
        second = jnp.sum(jnp.where(valid, mix(words + jnp.uint64(0xd1b54a32d192ed03)), 0),
                         dtype=jnp.uint64)
        return jax.lax.psum(jnp.stack([first, second]), ("x", "y"))  # exact-reduce: uint64 modular sum

    return jax.jit(shard_map(
        local, mesh=mesh_xy,
        in_specs=P() if flat is not None else P(None, "x", "y"),
        out_specs=P(), check_vma=False))


def _quantize_room(room):
    """Quantize multi-GiB room budgets via :func:`lxkit.memory.bucket`; keep ``None`` and ``RoomExhausted`` intact."""
    if room is None:
        return None
    from distrib_la import RoomExhausted
    if isinstance(room, RoomExhausted):
        return room
    from lxkit import memory
    return memory.bucket(room)


class _LocalCoulombProgram:
    """Single-exchange local batch_reshard Coulomb root program with lazy distributed retry."""

    def __init__(self, local_jit, fallback_builder, layout):
        self._local = local_jit
        self._fallback_builder = fallback_builder
        self._fallback = None
        self.dense_layout = layout
        self.lower = local_jit.lower

    def finish(self, args, result):
        out, failed = result
        if not bool(jax.device_get(failed)):
            return out
        del out
        if self._fallback is None:
            self._fallback = self._fallback_builder()
        return self._fallback(*args)

    def __call__(self, *args):
        return self.finish(args, self._local(*args))


@lru_cache(maxsize=8)
def _build_local_coulomb_cached(mesh_xy, n_packed: int, n_logical: int, dense_layout_name: str):
    """Cached local-batch H=V^(1/2) program, independent of transient room buckets."""
    import lxkit
    from distrib_la import checked_local_eigh
    from jax import shard_map

    face = NamedSharding(mesh_xy, P(None, "x", "y"))
    rep = NamedSharding(mesh_xy, P())
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    world = px * py
    m_loc, n_loc = n_packed // px, n_packed // py
    tol = float(n_logical * np.finfo(np.float64).eps)
    check_tol = max(1.0e-7, 1.0e3 * float(n_packed) * float(np.finfo(np.float64).eps))
    probe_k = 8
    probe_seed = 20261002

    @partial(jax.jit, in_shardings=(face,),
             out_shardings=((face, face, rep, rep), rep))
    def _local_sqrt_v(value):
        nb = int(value.shape[0])
        pad = (-nb) % world
        v_pad = jnp.pad(value, ((0, pad), (0, 0), (0, 0))) if pad else value
        local_b = (nb + pad) // world

        def _body(t):
            if world > 1:
                u = lxkit.all_to_all(
                    t.reshape(world, local_b, m_loc, n_loc),
                    ("x", "y"), split_axis=0, concat_axis=0, tiled=False)
                v_loc = u.reshape(px, py, local_b, m_loc, n_loc).transpose(
                    2, 0, 3, 1, 4).reshape(local_b, n_packed, n_packed)
            else:
                v_loc = t
            r = jax.lax.axis_index("x") * py + jax.lax.axis_index("y")
            real = (r * local_b + jnp.arange(local_b)) < nb
            has_real = jnp.any(real)

            def _compute(ops):
                v_in, real_mask = ops
                v_m = jnp.where(real_mask[:, None, None], v_in, 0.0)
                lam, vec = checked_local_eigh(v_m)
                vh = jnp.conj(jnp.swapaxes(vec, -1, -2))
                # Deterministic k=8 randomized Frobenius residual probe matching
                # distrib_la._result_check (||V Omega - U (Lambda (U^H Omega))||_F / ||V Omega||_F)
                # avoids a 3rd O(N^3) ZGEMM and extra N x N buffer.
                key = jax.random.PRNGKey(probe_seed)
                om_re = jax.random.normal(key, (n_packed, probe_k), dtype=jnp.float64)
                if jnp.issubdtype(v_m.dtype, jnp.complexfloating):
                    om_im = jax.random.normal(
                        jax.random.fold_in(key, 1), (n_packed, probe_k), dtype=jnp.float64
                    )
                    omega = (om_re + 1j * om_im).astype(v_m.dtype)
                else:
                    omega = om_re.astype(v_m.dtype)
                v_omega = v_m @ omega
                recon_omega = vec @ (lam[:, :, None] * (vh @ omega))
                vo_norm = jnp.linalg.norm(v_omega, axis=(-2, -1))
                err = jnp.linalg.norm(v_omega - recon_omega, axis=(-2, -1)) / jnp.maximum(
                    vo_norm, jnp.finfo(np.float64).tiny)
                scale = jnp.max(jnp.abs(lam), axis=-1, keepdims=True)
                supported = lam > tol * scale
                root = jnp.sqrt(jnp.where(supported, lam, 0.0))
                inv = jnp.where(supported, 1.0 / jnp.where(supported, root, 1.0), 0.0)
                h_out = (vec * root[:, None, :]) @ vh
                hi_out = (vec * inv[:, None, :]) @ vh
                finite = (jnp.all(jnp.isfinite(lam), axis=-1)
                          & jnp.all(jnp.isfinite(h_out), axis=(-2, -1))
                          & jnp.all(jnp.isfinite(hi_out), axis=(-2, -1))
                          & jnp.isfinite(err))
                fail_loc = (~finite) | ((vo_norm > 0.0) & (err > check_tol))
                neg_loc = jnp.any(lam < -tol * scale, axis=-1)
                rank_out = jnp.where(
                    real_mask,
                    jnp.sum(supported, axis=-1, dtype=jnp.int64),
                    jnp.int64(0),
                )
                neg_flag = jnp.any(jnp.where(real_mask, neg_loc, False))
                fail_flag = jnp.any(jnp.where(real_mask, fail_loc, False))
                return h_out, hi_out, neg_flag, fail_flag, rank_out

            def _idle(ops):
                v_in, _ = ops
                z = jnp.zeros_like(v_in)
                return (
                    z, z, jnp.bool_(False), jnp.bool_(False),
                    jnp.zeros((local_b,), dtype=jnp.int64),
                )

            h_loc, hi_loc, neg_any, fail_any, rank_loc = jax.lax.cond(
                has_real, _compute, _idle, (v_loc, real),
            )
            if world > 1:
                pair = jnp.stack((h_loc, hi_loc), axis=1).reshape(
                    local_b, 2, px, m_loc, py, n_loc
                ).transpose(2, 4, 0, 1, 3, 5).reshape(world, local_b, 2, m_loc, n_loc)
                pair_f = lxkit.all_to_all(
                    pair, ("x", "y"), split_axis=0, concat_axis=0, tiled=False
                ).reshape(nb + pad, 2, m_loc, n_loc)
                if pad:
                    pair_f = jax.lax.dynamic_slice_in_dim(pair_f, 0, nb, axis=0)
                h_f, hi_f = pair_f[:, 0], pair_f[:, 1]
                flags_g = jax.lax.psum(
                    jnp.stack((neg_any, fail_any)).astype(jnp.int32), ("x", "y")
                ) > 0  # exact-reduce: int32 boolean count
                neg_g, fail_g = flags_g[0], flags_g[1]
                ranks_all = jax.lax.all_gather(rank_loc, ("x", "y"), axis=0, tiled=True)
                ranks_g = jax.lax.dynamic_slice_in_dim(ranks_all, 0, nb, axis=0) if pad else ranks_all
            else:
                h_f, hi_f = h_loc[:nb], hi_loc[:nb]
                neg_g, fail_g = neg_any, fail_any
                ranks_g = rank_loc[:nb]
            return (h_f, hi_f, neg_g, ranks_g), fail_g

        return shard_map(
            _body, mesh=mesh_xy,
            in_specs=P(None, "x", "y"),
            out_specs=((P(None, "x", "y"), P(None, "x", "y"), P(), P()), P()),
            check_vma=False)(v_pad)

    return _LocalCoulombProgram(
        _local_sqrt_v,
        lambda: _rb_attr("_coulomb_algebra", _coulomb_algebra)(mesh_xy, n_packed, n_logical, "distributed"),
        dense_layout_name,
    )


def _coulomb_algebra(mesh_xy, n_packed, n_logical, layout="auto", room=None, nb=None):
    """One cached service plan for H=V^(1/2) and its supported inverse."""
    eff_nb = int(mesh_xy.size) if nb is None else max(1, int(nb))
    if room is None:
        from common.gpu_utils import shared_device_room
        room = shared_device_room("tangential bank Coulomb root eigh")
    return _coulomb_algebra_cached(
        mesh_xy, int(n_packed), int(n_logical), str(layout), _quantize_room(room), eff_nb)


@lru_cache(maxsize=8)
def _coulomb_algebra_cached(mesh_xy, n_packed, n_logical, layout, room=None, nb=None):
    """Cached builder for H=V^(1/2) and V^(-1/2), keyed on bucketed room and parent count."""
    import dataclasses
    from distrib_la import (ONE_DEVICE, ROUTE_BATCH_RESHARD, Plan, RoomExhausted,
                            analytic_op_bytes, checked_program, cuda_lhs_compiler_options,
                            decide_route, eigh_stack_proposal, matmul, mesh_platform, plan,
                            room_or_exhausted)
    _ns = _rb_attr("NamedSharding", NamedSharding)
    face = _ns(mesh_xy, P(None, "x", "y"))
    rep = _ns(mesh_xy, P())
    lhs_opts = cuda_lhs_compiler_options(mesh_xy)

    def _build_checked(eigh_plan, gemm_backend, gemm_route="auto"):
        @partial(checked_program, mesh=mesh_xy, out_shardings=(face, face, rep, rep),
                 in_shardings=(face,), compiler_options=lhs_opts)
        def sqrt_v(value):
            tolerance = n_logical * np.finfo(np.float64).eps
            lam, vectors = eigh_plan.batched(value, cut=tolerance)
            scale = jnp.max(jnp.abs(lam), axis=-1, keepdims=True)
            supported = lam > tolerance * scale
            root = jnp.sqrt(jnp.where(supported, lam, 0.0))
            h = matmul(vectors * root[:, None, :], vectors, transb="C",
                       mesh=mesh_xy, backend=gemm_backend, batched_route=gemm_route)
            inverse = jnp.where(supported, 1.0 / jnp.where(supported, root, 1.0), 0.0)
            hi = matmul(vectors * inverse[:, None, :], vectors, transb="C",
                        mesh=mesh_xy, backend=gemm_backend, batched_route=gemm_route)
            return h, hi, jnp.any(lam < -tolerance * scale), jnp.sum(supported, axis=-1)
        sqrt_v.dense_layout = "distributed" if gemm_backend == "distributed" else "local"
        return sqrt_v

    def _whole_mesh_eigh(req_backend):
        try:
            p = plan("eigh", mesh_xy, n=n_packed, backend=req_backend,
                     budget_bytes=0, price_only=True,
                     batched_route="auto")
        except (RuntimeError, ValueError):
            return None
        if (
            p.capacity_refusal is not None
            or p.is_native
            or p.backend == ONE_DEVICE
            or getattr(p, "batched_route", None) == ROUTE_BATCH_RESHARD
        ):
            return None
        return dataclasses.replace(
            p, budget_bytes=None, price_only=False, requested_batched_route="auto",
        )

    def _distributed_eigh_fallback():
        if world > 1:
            for req_be in ("distributed", "auto"):
                mesh_eig = _whole_mesh_eigh(req_be)
                if mesh_eig is not None:
                    return mesh_eig
            try:
                p = plan(
                    "eigh", mesh_xy, backend="distributed", batched_route="auto",
                    n=n_packed, budget_bytes=0, price_only=False,
                )
                if (
                    p.capacity_refusal is None
                    and p.backend != ONE_DEVICE
                    and getattr(p, "batched_route", None) != ROUTE_BATCH_RESHARD
                ):
                    return p
            except (RuntimeError, ValueError):
                pass
            exhausted = RoomExhausted(
                stage="tangential bank Coulomb root eigh (distributed)",
                priced_bytes=int(ws_coul),
                available_bytes=0,
            )
            return plan(
                "eigh", mesh_xy, backend="auto", batched_route="auto",
                n=n_packed, budget_bytes=exhausted,
            )
        return plan("eigh", mesh_xy, backend="auto", n=n_packed, budget_bytes=plan_room)

    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    world = px * py
    eff_nb = world if nb is None else max(1, int(nb))
    ws_coul = int(eigh_stack_proposal(mesh_xy, (eff_nb, n_packed, n_packed), np.complex128))
    single_ws_coul = int(analytic_op_bytes("eigh", n_packed, np.complex128))

    def _record(route: str, reason: str, r_bytes, ws_bytes=None):
        Plan.record_routing_decision(
            stage="bank.dispatch.coulomb_sqrt", op="coulomb_sqrt",
            shape=f"({eff_nb}, {n_packed}, {n_packed}) complex128",
            workspace_bytes=ws_coul if ws_bytes is None else int(ws_bytes),
            room_bytes=None if r_bytes is None else int(r_bytes),
            route=route, reason=reason, platform=mesh_platform(mesh_xy),
        )

    def _local_coulomb_kernel(rounds: int):
        if rounds <= 1 and ws_coul <= int(room):
            return _build_local_coulomb_cached(mesh_xy, n_packed, n_logical, "local")
        eig_loc = plan(
            "eigh", mesh_xy, backend="off", batched_route=ROUTE_BATCH_RESHARD,
            n=n_packed, budget_bytes=plan_room,
        )
        kernel_loc = _build_checked(eig_loc, "auto", gemm_route="auto")
        kernel_loc.eigh_plan = eig_loc
        return kernel_loc

    if room is None:
        raise ValueError(
            "GATE coulomb_algebra_room_unresolved: _coulomb_algebra_cached requires "
            "quantized room resolved by caller _coulomb_algebra() outside @lru_cache."
        )

    plan_room = (
        room if isinstance(room, RoomExhausted)
        else room_or_exhausted(
            room,
            stage="tangential bank Coulomb root eigh",
            priced_bytes=int(ws_coul),
            available_bytes=max(0, int(room)),
        )
    )

    if layout == "distributed":
        eig = _distributed_eigh_fallback()
        _record("distributed-face", f"explicit distributed layout ({eig.backend})", room)
        kernel = _build_checked(eig, "distributed", gemm_route="auto")
        kernel.eigh_plan = eig
        return kernel

    dec = decide_route(
        "eigh", nb=eff_nb, n=n_packed, dtype=np.complex128, mesh=mesh_xy,
        room=int(room), whole_mesh_available=(world > 1), record=False,
    )
    if dec.local_batch:
        _record("local-batch", dec.reason, room, dec.workspace_bytes)
        return _local_coulomb_kernel(dec.rounds)
    if single_ws_coul <= int(room) and world > 1:
        mesh_eig = _whole_mesh_eigh("distributed") or _whole_mesh_eigh("auto")
        if mesh_eig is not None:
            _record("distributed-face", dec.reason, room, dec.workspace_bytes)
            kernel = _build_checked(mesh_eig, "distributed", gemm_route="auto")
            kernel.eigh_plan = mesh_eig
            return kernel
        _record("local-batch", f"{dec.reason} (no whole-mesh library; local-batch fallback)", room)
        return _local_coulomb_kernel(dec.rounds)
    _record("distributed-face", dec.reason, room, dec.workspace_bytes)
    eig = _distributed_eigh_fallback()
    kernel = _build_checked(eig, "distributed", gemm_route="auto")
    kernel.eigh_plan = eig
    return kernel


def _coulomb_local_floor_bytes(proposed, batch: int, n: int, dtype, mesh_xy) -> int:
    """Zero-compile analytic lower bound on ``"local"`` Coulomb root program bytes/rank.

    Never calls ``response_dense_workspace(..., layout="local")`` (which compiles
    a local batched GEMM on CUDA).
    """
    from distrib_la import ROUTE_BATCH_RESHARD, local_eigh_workspace
    from lxkit import memory
    ranks = max(1, int(mesh_xy.size))
    dt = np.dtype(dtype)
    item = int(dt.itemsize)
    mat_bytes = int(n) * int(n) * item
    face_bytes = mat_bytes // ranks
    b = int(batch)
    local_b = -(-b // ranks)
    if isinstance(proposed, _LocalCoulombProgram):
        eigh_ws_lb = int(local_eigh_workspace(mesh_xy, local_b, int(n), dt, batched=True))
        return 2 * b * face_bytes + 2 * local_b * mat_bytes + eigh_ws_lb
    eig_plan = getattr(proposed, "eigh_plan", None)
    uses_batch_reshard = (
        eig_plan is not None
        and getattr(eig_plan, "batched_route", None) == ROUTE_BATCH_RESHARD
    )
    uses_distributed_ctx = (
        eig_plan is None or (
            getattr(eig_plan, "backend", None) not in ("native", "native2d", "one_device")
            and not uses_batch_reshard
        )
    )
    eigh_ws_lb = (
        int(local_eigh_workspace(mesh_xy, local_b, int(n), dt, batched=True))
        if uses_batch_reshard
        else 0
    )
    ctx_lb = int(memory.contexts().at(ranks)) if (ranks > 1 and uses_distributed_ctx) else 0
    return 2 * b * face_bytes + max(b * face_bytes, mat_bytes) + eigh_ws_lb + ctx_lb


def _select_coulomb_program(proposed, values, *, mesh_xy, n_logical, layout, room=None):
    """Admit the complete root program before running a whole-parent route."""
    from dataclasses import replace
    from lxkit import memory
    from runtime.aot_memory import compiled_price

    compiled_fn = _rb_attr("_compiled")
    dense_ws_fn = _rb_attr("response_dense_workspace")
    coul_alg_fn = _rb_attr("_coulomb_algebra", _coulomb_algebra)

    programs = {}
    ranks, n, batch = int(mesh_xy.size), int(values.shape[-1]), int(values.shape[0])
    proposed_layout = getattr(proposed, "dense_layout", layout)

    def price(candidate):
        import distrib_la
        kernel = (proposed if candidate == proposed_layout else
                  coul_alg_fn(mesh_xy, n, n_logical, candidate, room, nb=batch))
        programs[candidate] = kernel
        with distrib_la.pricing_only():
            executable = compiled_fn(kernel, (values,))
            eig_plan = getattr(kernel, "eigh_plan", None)
            uses_distributed_ctx = (
                not isinstance(kernel, _LocalCoulombProgram)
                and (eig_plan is None or (
                    eig_plan.backend not in ("native", "native2d", "one_device")
                    and getattr(eig_plan, "batched_route", None) != distrib_la.ROUTE_BATCH_RESHARD
                ))
            )
            native = dense_ws_fn(mesh_xy, n, batch, candidate,
                with_eigh=not isinstance(kernel, _LocalCoulombProgram),
                eigh_plan=eig_plan)
            if isinstance(kernel, _LocalCoulombProgram):
                local_b = -(-batch // max(1, ranks))
                loc_eigh = int(distrib_la.local_eigh_workspace(
                    mesh_xy, local_b, int(n), values.dtype, batched=True,
                ))
                native = dict(
                    native,
                    eigh=int(native.get("eigh", 0)) + loc_eigh,
                    total=int(native["total"]) + loc_eigh,
                )
        source = f"compiled {candidate} Coulomb roots plus native workspace"
        return replace(compiled_price(compiled=executable, extra=native["total"],
                         ranks=ranks, face=True, source=source,
                         contexts=ranks > 1 and uses_distributed_ctx),
                         whole=n if candidate == "local" else 0)

    candidates = (proposed_layout,) if proposed_layout != "local" else ("local", "distributed")
    admit_room = memory.room() if room is None else max(0, int(room))
    if (
        len(candidates) > 1
        and candidates[0] == "local"
        and ranks > 1
        and _coulomb_local_floor_bytes(proposed, batch, n, values.dtype, mesh_xy) > admit_room
    ):
        candidates = ("distributed",)
    chosen = memory.admit("Coulomb root program",
        [(candidate, lambda candidate=candidate: price(candidate)) for candidate in candidates],
        admit_room)
    return programs[chosen]


@lru_cache(maxsize=8)
def _coulomb_pack(basis, mesh_xy):
    def pack_coulomb(v):
        return basis.pack_operator(v, spec=P(None, "x", "y"))
    return jax.jit(pack_coulomb)


def release_coulomb_cache(*, force: bool = False):
    """Release the bare-operator, root, and photon-V host holds after their last screening use."""
    roots_d = _rb_attr("_COULOMB_ROOTS", _COULOMB_ROOTS)
    ops_d = _rb_attr("_COULOMB_OPERATORS", _COULOMB_OPERATORS)
    digs_d = _rb_attr("_OPERATOR_DIGESTS", _OPERATOR_DIGESTS)
    pv_d = _rb_attr("_PHOTON_V_HOST", _PHOTON_V_HOST)
    pinned_tokens: set = set()
    for d in {id(roots_d): roots_d, id(_COULOMB_ROOTS): _COULOMB_ROOTS}.values():
        for k, roots in list(d.items()):
            pinned = (not force) and any(_is_pinned_by_root_holder(item) for item in roots[:2])
            if pinned:
                if isinstance(k, tuple) and k:
                    pinned_tokens.add(k[0])
                continue
            d.pop(k, None)
            for item in roots[:2]:
                if force or not _is_pinned_by_root_holder(item):
                    q_store.release_non_resident(item)
    if not force:
        for holder in list(_LIVE_ROOT_HOLDERS):
            tok = getattr(holder, "_pinned_operator_token", None)
            if tok is not None and getattr(holder, "_pinned_operator", None) is not None:
                pinned_tokens.add(tok)
    if force or not pinned_tokens:
        ops_d.clear()
        _COULOMB_OPERATORS.clear()
    else:
        for d in {id(ops_d): ops_d, id(_COULOMB_OPERATORS): _COULOMB_OPERATORS}.values():
            for tok in list(d):
                if tok not in pinned_tokens:
                    d.pop(tok, None)
    digs_d.clear()
    _OPERATOR_DIGESTS.clear()
    pv_d.clear()
    _PHOTON_V_HOST.clear()


def _spill_coulomb_cache_gpu(*, keep_sqrt: bool = False) -> None:
    """Spill any live GPU ``jax.Array`` entries in ``_COULOMB_ROOTS`` to host RAM (0 recompute)."""
    from common import collectives as _coll_c
    from .v_source import is_v_source

    roots_d = _rb_attr("_COULOMB_ROOTS", _COULOMB_ROOTS)

    def _spill_one(val):
        if val is None or is_v_source(val):
            return val, False
        st = q_store.try_wrap_q_store(val)
        if st is not None and st.is_resident and not st.is_deleted():
            return _coll_c.spill_to_host(st.raw, delete=True), True
        return val, False

    for k, (h_val, hi_val, ranks) in list(roots_d.items()):
        h_val, ch_h = (h_val, False) if keep_sqrt else _spill_one(h_val)
        hi_val, ch_hi = _spill_one(hi_val)
        if ch_h or ch_hi:
            roots_d[k] = (h_val, hi_val, ranks)


def _predict_roots_staged(meta, config, bank_io, mesh_xy, q_span, *, wfns=None) -> bool:
    """Analytically predict whether Coulomb roots will be host/disk-staged (0 B GPU allocation)."""
    if "photon_v" in bank_io:
        return False
    from .v_source import VSource, is_v_source
    resource = bank_io["coulomb"]
    basis = meta.mu_basis
    token = resource.get("operator")
    roots_d = _rb_attr("_COULOMB_ROOTS", _COULOMB_ROOTS)
    ops_d = _rb_attr("_COULOMB_OPERATORS", _COULOMB_OPERATORS)
    if token is not None:
        key = (token, (int(q_span[0]), int(q_span[1])),
               basis.n_packed, basis.n_logical, basis, mesh_xy)
        held = roots_d.get(key)
        if held is not None and held[0] is not None and not held[0].is_deleted():
            return bool(is_v_source(held[0]) and not held[0].is_resident)
    if resource.get("path") is None and token in ops_d:
        v_src = VSource.of(ops_d[token])
        use_staged, _ = _rb_attr("_should_stage_coulomb_roots", _should_stage_coulomb_roots)(
            meta, config, bank_io, mesh_xy, q_span, v_src, wfns=wfns,
        )
        return bool(use_staged)
    return False


def _bucket_coulomb_eigh_room(
    stage: str,
    mesh_xy,
    *,
    stage_plan: _stage_plan_mod.StagePlan | None = None,
    room_bytes: int | None = None,
):
    """Resolve bucketed eigh room (or ``RoomExhausted``) from a StagePlan snapshot."""
    from common.gpu_utils import device_budget_bytes
    from distrib_la import room_or_exhausted

    eff_plan = (
        stage_plan.with_updates(entry_room_bytes=max(0, int(room_bytes)))
        if (stage_plan is not None and room_bytes is not None)
        else stage_plan
    )
    _, room_q = _stage_plan_mod.resolve_room(
        stage, mesh_xy=mesh_xy, stage_plan=eff_plan, room_bytes=room_bytes,
    )
    budget = int(eff_plan.budget_bytes) if eff_plan is not None else int(device_budget_bytes())
    return room_or_exhausted(room_q, stage=stage, priced_bytes=max(0, budget - room_q), available_bytes=budget)


@lru_cache(maxsize=32)
def _coulomb_recon_1q_program(
    mesh_xy, n_packed: int, n_logical: int, *, power: str, donate_vectors: bool = False,
    batch_width: int = 1,
):
    """Reconstruct ``H = V^(1/2)`` or ``H_pinv = V^(-1/2)`` from ``(vectors, lam)``."""
    from distrib_la import cuda_lhs_jit, panel_matmul

    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    tile_bytes = 16 * max((n_packed // px) * (n_packed // py), n_packed // px + n_packed // py)
    panel_cap = max(1, min(max(1, int(batch_width)) * int(tile_bytes), 256 << 20))
    face, rep = NamedSharding(mesh_xy, P(None, "x", "y")), NamedSharding(mesh_xy, P())
    tol = float(int(n_logical) * np.finfo(np.float64).eps)
    donate = (0,) if donate_vectors else ()
    checked = power in ("sqrt", "inv_sqrt_checked")
    invert = power != "sqrt"

    @cuda_lhs_jit(mesh_xy, donate_argnums=donate, out_shardings=((face, rep, rep, rep) if checked else (face, rep)))
    def _recon(vectors, lam):
        scale = jnp.max(jnp.abs(lam), axis=-1, keepdims=True)
        supported = lam > tol * scale
        root = jnp.sqrt(jnp.where(supported, lam, 0.0))
        weights = jnp.where(supported, 1.0 / jnp.where(supported, root, 1.0), 0.0) if invert else root
        out = panel_matmul(vectors * weights[:, None, :], vectors, mesh=mesh_xy, panel_bytes=panel_cap, transb="C")
        if checked:
            fin = jnp.all(jnp.isfinite(lam)) & jnp.all(jnp.isfinite(vectors)) & jnp.all(jnp.isfinite(out))
            return out, jnp.any(lam < -tol * scale), jnp.sum(supported, axis=-1), fin
        return out, jnp.all(jnp.isfinite(lam)) & jnp.all(jnp.isfinite(out))

    return _recon


def _should_stage_coulomb_roots(meta, config, bank_io, mesh_xy, q_span, v_src, *, wfns=None):
    """Decide whether to compute/cache ``(H, H_pinv)`` 1-q into ``QHostSpill`` / ``QDiskSpill``."""
    force_opt = bank_io.get("_force_staged_roots") if isinstance(bank_io, dict) else None
    if force_opt is False:
        return False, None
    if force_opt == "disk":
        return True, True
    if force_opt in (True, "host"):
        return True, False
    if not v_src.is_resident:
        return True, None
    plan = bank_io.get("host_staging_plan") if isinstance(bank_io, dict) else None
    if plan is not None and getattr(plan, "mode", None) == "host_staged":
        return True, None
    from distrib_la import mesh_platform
    plat = str(mesh_platform(mesh_xy)).upper()
    if plat == "CPU":
        return False, None
    from common.gpu_utils import device_budget_bytes
    from lxkit import memory as _lx_mem
    from .screening import (
        psi_face_bytes_per_rank,
        tangential_coulomb_roots_resident_peak,
    )
    from .w_dyson import dyson_lu_workspace, dyson_room
    nq = max(1, int(q_span[1]) - int(q_span[0]))
    n_packed = int(meta.mu_basis.n_packed)
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    ranks = max(1, px * py)
    f_bytes = psi_face_bytes_per_rank(
        wfns if wfns is not None else (bank_io.get("wfns") if isinstance(bank_io, dict) else None),
        mesh_xy,
    )
    budget = float(device_budget_bytes())
    ctx_b = float(_lx_mem.contexts().at(ranks)) if ranks > 1 else 0.0
    from lxkit import leg_for_platform as _leg_for_plat
    lu_ws = 0.0
    if ranks > 1 and _leg_for_plat(plat).accelerator and budget > 0.0:
        try:
            rm = dyson_room(
                n_packed, nq, ranks, budget, ctx_b,
                allocator_room=max(0.0, budget - f_bytes),
                q_chunk=1, host_staged_tier=2,
            )
            lu_ws = float(dyson_lu_workspace(n_packed, px, py, platform=plat, room=rm).at(ranks))
        except (ValueError, RuntimeError):
            lu_ws = 0.0
    _, _, root_peak = tangential_coulomb_roots_resident_peak(
        n_mu=n_packed, n_q=nq, ranks=ranks, F_bytes=f_bytes,
        lu_ws_bytes=lu_ws, contexts_bytes=ctx_b, budget_bytes=budget,
    )
    if budget > 0.0 and root_peak > 0.90 * budget:
        return True, None
    return False, None


def _coulomb_roots_staged_1q(
    meta, basis, resource, layout, mesh_xy, q_span, *,
    wfns=None, bank_io=None, force_disk=None, need_sqrt: bool = True, need_inv: bool = True,
    stage_plan: _stage_plan_mod.StagePlan | None = None,
    room_bytes: int | None = None,
    receipt: dict | None = None,
    live_host_bytes: float = 0.0,
):
    """Build ``(H, H_pinv)`` via room-sized ``B_q = k * P`` batched (or 1-q) ``eigh`` via ``staged_q_sweep`` + ``QStore``."""
    from common import collectives
    from common.gpu_utils import device_budget_bytes
    from common.q_sweep import staged_q_sweep
    import distrib_la as _dla
    from distrib_la import checked_local_eigh, mesh_platform, plan as linalg_plan, workspace_bytes_per_rank
    from .screening import psi_face_bytes_per_rank
    from .v_source import VSource
    from .w_dyson import staged_batch_q_width

    v_obj = _rb_attr("_COULOMB_OPERATORS", _COULOMB_OPERATORS)[resource["operator"]]
    v_src = VSource.of(v_obj)
    q0, q1 = int(q_span[0]), int(q_span[1])
    nq = q1 - q0
    n_packed, n_logical = int(basis.n_packed), int(basis.n_logical)
    if not need_sqrt and not need_inv:
        return None, None, [n_logical] * nq
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    ranks = max(1, px * py)
    face = NamedSharding(mesh_xy, P(None, "x", "y"))
    face_bytes = 16 * n_packed * n_packed // ranks
    qm_bytes = nq * face_bytes

    platform = str(mesh_platform(mesh_xy)).upper()
    is_cpu = platform == "CPU"
    _sp_for_host = stage_plan if (stage_plan is not None and stage_plan.host_budget_bytes > 0) else None
    host_cap = None if (is_cpu or force_disk is not None) else float(
        _stage_plan_mod.resolve_host_budget("response_bank.coulomb_roots_host", stage_plan=_sp_for_host, host_fraction=0.50)
    )
    spill_mult = float(int(bool(need_sqrt)) + int(bool(need_inv)))
    v_host_bytes = float(int(v_src.shape[0]) * face_bytes) if v_src.tier == "host" else 0.0
    eff_live_host = max(0.0, float(live_host_bytes)) + v_host_bytes
    use_disk = bool(collectives.should_use_disk_q_spill(
        qm_bytes=spill_mult * float(qm_bytes), host_budget_bytes=host_cap,
        live_host_bytes=eff_live_host, is_cpu=is_cpu, force=force_disk,
    ))
    if collectives.process_count() > 1:
        gathered = np.asarray(
            collectives.all_gather_processes(np.asarray(int(use_disk), dtype=np.int8))
        )
        use_disk = bool(np.any(gathered))
    out_tier: _stage_plan_mod.Tier = "disk" if use_disk else "host"
    scratch_dir = bank_io.get("root") if isinstance(bank_io, dict) else None
    _alloc_root = lambda tag: q_store.allocate_q_store(
        (nq, n_packed, n_packed), np.complex128, face, tier=out_tier, scratch_dir=scratch_dir, tag=tag, preallocate=True,
    )
    h_store = None
    hi_store = None
    try:
        h_store = _alloc_root("coulomb_h") if need_sqrt else None
        hi_store = _alloc_root("coulomb_hi") if need_inv else None
        eigh_room = _bucket_coulomb_eigh_room(
            "tangential 1-q Coulomb root eigh",
            mesh_xy,
            stage_plan=stage_plan,
            room_bytes=room_bytes,
        )
        eigh_plan = linalg_plan(
            "eigh", mesh_xy, backend="auto", n=n_packed,
            budget_bytes=eigh_room,
        )
        eff_wfns = wfns if wfns is not None else (bank_io.get("wfns") if isinstance(bank_io, dict) else None)
        f_bytes = psi_face_bytes_per_rank(eff_wfns, mesh_xy)
        try:
            dev_budget = (
                float(stage_plan.budget_bytes)
                if (stage_plan is not None and stage_plan.budget_bytes > 0)
                else float(device_budget_bytes())
            )
            avail_room = max(0.0, dev_budget - float(f_bytes))
        except Exception:
            avail_room = 0.0
        from lxkit import memory as _lx_mem_bq
        b_q = (
            staged_batch_q_width(
                nq, n_packed, ranks, avail_room, matrices_per_q=5.0, max_mult=16,
            )
            if (
                isinstance(eigh_plan, _dla.Plan)
                and not (_lx_mem_bq.force_distributed_la() and ranks > 1)
                and (n_packed % px == 0)
                and (n_packed % py == 0)
            )
            else 1
        )
        try:
            eigh_ws_est = (
                int(workspace_bytes_per_rank(
                    eigh_plan, "eigh", ((1, n_packed, n_packed),), np.complex128, checked=True,
                ))
                if b_q == 1 else int(2 * ranks * face_bytes)
            )
        except Exception:
            eigh_ws_est = 0
        tol = float(n_logical * np.finfo(np.float64).eps)
        recon_sqrt = (
            _coulomb_recon_1q_program(
                mesh_xy, n_packed, n_logical, power="sqrt", donate_vectors=(not need_inv),
                batch_width=b_q,
            )
            if need_sqrt else None
        )
        recon_inv = (
            _coulomb_recon_1q_program(
                mesh_xy, n_packed, n_logical,
                power=("inv_sqrt" if need_sqrt else "inv_sqrt_checked"),
                donate_vectors=True,
                batch_width=b_q,
            )
            if need_inv else None
        )
        force_vac = bank_io.get("_force_vacate_coulomb") if isinstance(bank_io, dict) else None
        need_keep_mask = basis.n_packed > basis.n_canonical
        if need_keep_mask:
            from common.collectives import device_put_process_local_cached
            mx = device_put_process_local_cached(
                basis.packed_roundtrip_keep_mask(px), NamedSharding(mesh_xy, P("x")),
            )
            my = device_put_process_local_cached(
                basis.packed_roundtrip_keep_mask(py), NamedSharding(mesh_xy, P("y")),
            )
            q0_zero = device_put_process_local_cached(np.int32(0), NamedSharding(mesh_xy, P()))

        _linalg_failed = getattr(_dla, "LinalgFailed", None)
        _retry_exc_types = (
            (ValueError, _linalg_failed)
            if (isinstance(_linalg_failed, type) and issubclass(_linalg_failed, BaseException))
            else (ValueError,)
        )

        def _apply_mask_if_needed(arr, *, is_raw_in: bool):
            if not need_keep_mask:
                return arr
            prog = _coulomb_keep_mask_kernel(mesh_xy, int(arr.shape[0]))
            masked = prog(arr, q0_zero, mx, my)
            if masked is not arr and not is_raw_in and arr is not v_src.source:
                collectives.release_host_spill(arr)
            return masked

        ranks_out: list[int] = []
        peak_est = f_bytes + float(max(4, 5 * b_q)) * float(face_bytes) + float(eigh_ws_est)

        def _step(chunk_in, q_chunk, pos_chunk, reload_fn):
            qn = len(q_chunk)
            v_in = chunk_in[0]
            v_work = lam = vectors = h_b = hi_b = None
            try:
                if b_q == 1 and v_src.is_resident and v_in is v_src.source:
                    v_work = q_store.copy_q_array(v_in, mesh_xy)
                else:
                    v_work = v_in
                v_work = _apply_mask_if_needed(v_work, is_raw_in=(v_work is v_in))
                if eigh_plan.is_native and ranks == 1:
                    lam, vectors = checked_local_eigh(v_work)
                else:
                    eigh_kw = (
                        dict(cut=tol, _route=_dla.ROUTE_BATCH_RESHARD)
                        if b_q > 1 else dict(cut=tol, donate=True)
                    )
                    try:
                        lam, vectors = eigh_plan.batched(v_work, **eigh_kw)
                    except _retry_exc_types as _eigh_exc:
                        _is_check_fail = (
                            (_linalg_failed is not None and isinstance(_eigh_exc, _linalg_failed))
                            or "distrib_la_result_check" in str(_eigh_exc)
                        )
                        if not _is_check_fail:
                            raise
                        if v_work is not None and v_work is not v_in and v_work is not v_src.source:
                            collectives.release_host_spill(v_work)
                        v_work = None
                        v_rel = reload_fn(0)
                        v_work = _apply_mask_if_needed(v_rel, is_raw_in=False)
                        retry_kw = (
                            dict(cut=tol, donate=False, _route=_dla.ROUTE_BATCH_RESHARD)
                            if b_q > 1 else dict(cut=tol, donate=False)
                        )
                        lam, vectors = eigh_plan.batched(v_work, **retry_kw)
                if vectors is not v_work and v_work is not v_in and v_work is not v_src.source:
                    collectives.release_host_spill(v_work)
                v_work = None

                if need_sqrt:
                    h_b, neg_b, rank_b, fin_h = recon_sqrt(vectors, lam)
                    fin_h_val, neg_val, rank_val = jax.device_get((fin_h, neg_b, rank_b))
                    if not bool(fin_h_val):
                        raise ValueError(
                            "GATE response_coulomb_finite: non-finite Coulomb eigenpairs or V^(1/2) factor"
                        )
                    if bool(neg_val):
                        raise ValueError("GATE response_coulomb_psd: resolved negative eigenvalue")
                    ranks_out.extend(int(r_i) for r_i in np.asarray(rank_val).reshape(-1)[:qn])
                    if need_inv:
                        h_out = h_b
                        if int(h_out.shape[0]) > qn:
                            h_out = q_store.slice_q_span(h_b, 0, qn, mesh_xy)
                            collectives.release_host_spill(h_b)
                        h_b = None
                        h_store.put_device(pos_chunk[0], h_out, delete=True)

                if need_inv:
                    if need_sqrt:
                        hi_b, fin_hi = recon_inv(vectors, lam)
                        if not bool(jax.device_get(fin_hi)):
                            raise ValueError(
                                "GATE response_coulomb_finite: non-finite Coulomb V^(-1/2) factor"
                            )
                    else:
                        hi_b, neg_b, rank_b, fin_hi = recon_inv(vectors, lam)
                        fin_hi_val, neg_val, rank_val = jax.device_get((fin_hi, neg_b, rank_b))
                        if not bool(fin_hi_val):
                            raise ValueError(
                                "GATE response_coulomb_finite: non-finite Coulomb eigenpairs or V^(-1/2) factor"
                            )
                        if bool(neg_val):
                            raise ValueError("GATE response_coulomb_psd: resolved negative eigenvalue")
                        ranks_out.extend(int(r_i) for r_i in np.asarray(rank_val).reshape(-1)[:qn])
                    if hi_b is not vectors:
                        collectives.release_host_spill(vectors)
                    vectors = None
                    collectives.release_host_spill(lam)
                    lam = None
                    return (None, hi_b)
                collectives.release_host_spill(vectors)
                vectors = None
                collectives.release_host_spill(lam)
                lam = None
                return (h_b, None)
            except BaseException:
                for _buf in (v_work, lam, vectors, h_b, hi_b):
                    if _buf is not None and _buf is not v_in and _buf is not v_src.source:
                        collectives.release_host_spill(_buf)
                raise

        with timing.section("bank.dispatch.coulomb_sqrt",
                            label="tangential bank coulomb_sqrt dispatch"):
            _coul_t0 = time.monotonic()
            staged_q_sweep(
                range(q0, q1),
                mesh_xy=mesh_xy,
                batch_q=b_q,
                pad_mode="edge",
                inputs=(v_src,),
                outputs=(h_store, hi_store),
                step_fn=_step,
                wfns=eff_wfns,
                vacate_peak_bytes=peak_est,
                vacate_label=(
                    f"tangential {b_q}-q batched Coulomb roots" if b_q > 1
                    else "tangential 1-q Coulomb roots"
                ),
                force_vacate=force_vac,
                overlap_d2h=True,
                cleanup_outputs_on_error=True,
            )
            if receipt is not None:
                secs = receipt.setdefault("seconds", {})
                secs["coulomb_sqrt_dispatch"] = (
                    secs.get("coulomb_sqrt_dispatch", 0.0) + time.monotonic() - _coul_t0
                )
        return (
            VSource.of(h_store) if h_store is not None else None,
            VSource.of(hi_store) if hi_store is not None else None,
            ranks_out,
        )
    except BaseException:
        if h_store is not None:
            h_store.release()
        if hi_store is not None:
            hi_store.release()
        raise


def _coulomb_batch(
    meta, config, bank_io, mesh_xy, q_span, execute, *,
    allow_staged: bool = False, need_sqrt: bool = True, need_inv: bool = True, wfns=None,
    stage_plan: _stage_plan_mod.StagePlan | None = None,
    room_bytes: int | None = None,
    cache_inv: bool = False,
):
    """Read one authenticated canonical V batch; convert through its owner."""
    if "photon_v" in bank_io:
        value = bank_io["photon_v"][q_span[0]:q_span[1]]
        return value, None, [value.shape[-1]] * (q_span[1] - q_span[0])
    from .v_source import VSource, is_v_source
    basis = meta.mu_basis
    resource = bank_io["coulomb"]
    layout = _rb_attr("dense_layout")(meta, config, mesh_xy, basis.n_packed)
    token = resource.get("operator")
    key = None if token is None else (token, (int(q_span[0]), int(q_span[1])),
                                      basis.n_packed, basis.n_logical, basis, mesh_xy)
    face = NamedSharding(mesh_xy, P(None, "x", "y"))
    roots_d = _rb_attr("_COULOMB_ROOTS", _COULOMB_ROOTS)
    ops_d = _rb_attr("_COULOMB_OPERATORS", _COULOMB_OPERATORS)

    def usable(roots, *, require_sqrt: bool = True, require_inv: bool = True):
        if roots is None:
            return False
        h_val, hi_val = roots[0], roots[1]
        if require_sqrt and h_val is None:
            return False
        if require_inv and hi_val is None:
            return False
        for value in (h_val, hi_val):
            if value is None:
                continue
            if is_v_source(value):
                if value.is_deleted():
                    return False
            else:
                target = q_store.try_wrap_q_store(value, mesh_xy=mesh_xy) or value
                if target.is_deleted() or target.sharding != face:
                    return False
        return True

    def _evict_entry(stale_key):
        old = roots_d.pop(stale_key, None)
        if old is not None:
            for item in old[:2]:
                if not _is_pinned_by_root_holder(item):
                    q_store.release_non_resident(item)

    def _materialize_span(cover, a: int, b: int):
        h_cov, hi_cov, r_cov = cover
        full_span = (a == 0 and b == len(r_cov))
        ranks_slice = list(r_cov) if full_span else list(r_cov[a:b])
        if is_v_source(h_cov) or is_v_source(hi_cov):
            if allow_staged:
                if full_span:
                    return (
                        h_cov if need_sqrt else None,
                        hi_cov if need_inv else None,
                        ranks_slice,
                    )
                row_range = list(range(a, b))
                return (
                    (h_cov.select_rows(row_range) if (need_sqrt and h_cov is not None) else None),
                    (hi_cov.select_rows(row_range) if (need_inv and hi_cov is not None) else None),
                    ranks_slice,
                )
            h_out = h_cov.read_q_span(a, b, mesh_xy) if (need_sqrt and h_cov is not None) else None
            hi_out = hi_cov.read_q_span(a, b, mesh_xy) if (need_inv and hi_cov is not None) else None
            return h_out, hi_out, ranks_slice

        def _take_root(arr):
            if arr is None:
                return None
            st = q_store.wrap_q_store(arr, mesh_xy=mesh_xy)
            if full_span:
                return st.raw if st.is_resident else st.materialize_device(consume=False)
            return st.get_device(a, b, mesh_xy=mesh_xy)

        return (
            _take_root(h_cov) if need_sqrt else None,
            _take_root(hi_cov) if need_inv else None,
            ranks_slice,
        )

    for stale_dead in [
        k for k, v in list(roots_d.items())
        if not usable(v, require_sqrt=False, require_inv=False)
    ]:
        _evict_entry(stale_dead)
    held = roots_d.get(key)
    if usable(held, require_sqrt=need_sqrt, require_inv=need_inv):
        return _materialize_span(held, 0, len(held[2]))
    partial_cover_key = None
    partial_cover = None
    if key is not None:
        for k_entry, cover in list(roots_d.items()):
            k_token, (k_lo, k_hi), *k_rest = k_entry
            if (k_token == token and tuple(k_rest) == key[2:] and k_lo <= key[1][0]
                    and key[1][1] <= k_hi):
                if usable(cover, require_sqrt=need_sqrt, require_inv=need_inv):
                    a, b = key[1][0] - k_lo, key[1][1] - k_lo
                    return _materialize_span(cover, a, b)
                if (partial_cover is None
                        and usable(cover, require_sqrt=False, require_inv=False)
                        and (cover[0] is not None or cover[1] is not None)):
                    partial_cover_key = k_entry
                    partial_cover = cover

    use_staged = False
    force_disk = None
    v_src = None
    if resource.get("path") is None:
        v_src = VSource.of(ops_d[resource["operator"]])
        use_staged, force_disk = _rb_attr("_should_stage_coulomb_roots", _should_stage_coulomb_roots)(
            meta, config, bank_io, mesh_xy, q_span, v_src, wfns=wfns,
        )

    staged_fn = _rb_attr("_coulomb_roots_staged_1q", _coulomb_roots_staged_1q)
    roots_fn = _rb_attr("_coulomb_roots", _coulomb_roots)
    exec_receipt = getattr(execute, "_receipt", None)

    def _obj_host_bytes(obj) -> float:
        if obj is None:
            return 0.0
        ranks_xy = max(1, int(mesh_xy.shape["x"]) * int(mesh_xy.shape["y"]))
        if is_v_source(obj):
            if obj.tier != "host" or obj.is_deleted():
                return 0.0
            return float(int(np.prod(obj.shape, dtype=np.int64)) * int(np.dtype(obj.dtype).itemsize) // ranks_xy)
        from common import collectives as _coll
        if _coll.is_host_spill(obj) and not _coll.is_disk_spill(obj) and not obj.is_deleted():
            return float(int(np.prod(obj.shape, dtype=np.int64)) * int(np.dtype(obj.dtype).itemsize) // ranks_xy)
        return 0.0

    if (partial_cover is not None and resource.get("path") is None
            and (use_staged or is_v_source(partial_cover[0]) or is_v_source(partial_cover[1]))):
        cov_lo, cov_hi = partial_cover_key[1]
        h_cov, hi_cov, r_cov = partial_cover
        miss_sqrt = bool(need_sqrt) and (h_cov is None)
        miss_inv = bool(need_inv or (cache_inv and miss_sqrt)) and (hi_cov is None)
        cov_live_host = _obj_host_bytes(h_cov) + _obj_host_bytes(hi_cov)
        h_add, hi_add, r_add = staged_fn(
            meta, basis, resource, layout, mesh_xy, (cov_lo, cov_hi),
            wfns=wfns, bank_io=bank_io, force_disk=force_disk,
            need_sqrt=miss_sqrt, need_inv=miss_inv,
            stage_plan=stage_plan, room_bytes=room_bytes,
            receipt=exec_receipt, live_host_bytes=cov_live_host,
        )
        merged = (
            h_add if miss_sqrt else h_cov,
            hi_add if miss_inv else hi_cov,
            r_cov if len(r_cov) == (cov_hi - cov_lo) else r_add,
        )
        roots_d[partial_cover_key] = merged
        for stale in [k for k in list(roots_d) if k != partial_cover_key]:
            _evict_entry(stale)
        return _materialize_span(merged, int(q_span[0]) - cov_lo, int(q_span[1]) - cov_lo)

    compute_span = (int(q_span[0]), int(q_span[1]))
    cache_key = key
    if (use_staged and key is not None and v_src is not None
            and (compute_span[1] - compute_span[0]) < int(mesh_xy.size)):
        q_irr_all = resource.get("q_irr_full_idx")
        nq_total = int(v_src.shape[0]) if q_irr_all is None else min(len(q_irr_all), int(v_src.shape[0]))
        if (nq_total >= int(mesh_xy.size)
                and 0 <= compute_span[0] < compute_span[1] <= nq_total
                and compute_span != (0, nq_total)):
            compute_span = (0, nq_total)
            cache_key = (token, compute_span, *key[2:])

    if use_staged:
        compute_inv = bool(need_inv or (cache_inv and need_sqrt))
        existing_roots_host = sum(
            _obj_host_bytes(cent[0]) + _obj_host_bytes(cent[1])
            for cent in roots_d.values()
        )
        h, hi, ranks = staged_fn(
            meta, basis, resource, layout, mesh_xy, compute_span,
            wfns=wfns, bank_io=bank_io, force_disk=force_disk,
            need_sqrt=bool(need_sqrt), need_inv=compute_inv,
            stage_plan=stage_plan, room_bytes=room_bytes,
            receipt=exec_receipt, live_host_bytes=existing_roots_host,
        )
    else:
        h, hi, ranks = roots_fn(
            meta, basis, resource, layout, mesh_xy, compute_span, execute,
            stage_plan=stage_plan, room_bytes=room_bytes,
        )
    if cache_key is not None:
        for stale in [k for k in list(roots_d) if k != cache_key]:
            _evict_entry(stale)
        roots_d[cache_key] = (h, hi, ranks)
    a_off = int(q_span[0]) - compute_span[0]
    b_off = int(q_span[1]) - compute_span[0]
    return _materialize_span((h, hi, ranks), a_off, b_off)


@lru_cache(maxsize=16)
def _coulomb_keep_mask_program(mesh_xy, width: int):
    """Rank-local mask reproducing ``pack_operator(unpack_operator(v[q0:q0 + width]))`` (0 all-to-alls)."""
    from jax import shard_map
    w_i = int(width)

    def _mask(v_loc, q0, mx_loc, my_loc):
        sl = jax.lax.dynamic_slice_in_dim(v_loc, q0, w_i, axis=0)
        return jnp.where(mx_loc[None, :, None] & my_loc[None, None, :], sl, jnp.zeros((), sl.dtype))

    return jax.jit(shard_map(
        _mask, mesh=mesh_xy,
        in_specs=(P(None, "x", "y"), P(), P("x"), P("y")),
        out_specs=P(None, "x", "y"), check_vma=False))


class _BoundQ0KeepMask:
    """Thin non-cached compatibility wrapper binding a runtime ``q0`` onto ``_coulomb_keep_mask_program``."""

    __slots__ = ("_prog", "_mesh_xy", "_q0")

    def __init__(self, prog, mesh_xy, q0: int):
        self._prog = prog
        self._mesh_xy = mesh_xy
        self._q0 = int(q0)

    def _q0_dev(self):
        from common.collectives import device_put_process_local_cached
        return device_put_process_local_cached(
            np.int32(self._q0), NamedSharding(self._mesh_xy, P()),
        )

    def __call__(self, v, mx, my):
        return self._prog(v, self._q0_dev(), mx, my)

    def lower(self, v, mx, my):
        return self._prog.lower(v, self._q0_dev(), mx, my)


def _coulomb_keep_mask_kernel(mesh_xy, width_or_q0: int, q1: int | None = None):
    """Return the cached ``(mesh_xy, width)`` keep-mask JIT (accepts legacy ``(mesh_xy, q0, q1)`` too)."""
    if q1 is None:
        return _coulomb_keep_mask_program(mesh_xy, int(width_or_q0))
    q0_i, q1_i = int(width_or_q0), int(q1)
    return _BoundQ0KeepMask(_coulomb_keep_mask_program(mesh_xy, q1_i - q0_i), mesh_xy, q0_i)


def _coulomb_canonical_pack(basis, mesh_xy, q0, q1):
    """Non-cached callable applying the cached ``(mesh_xy, width)`` keep-mask with zero pinned device arrays."""
    q0_i, q1_i = int(q0), int(q1)
    if basis.n_packed <= basis.n_canonical:
        q_slice_fn = _rb_attr("_q_span_slice")

        def _slice_only(v):
            return v if (q0_i == 0 and q1_i == int(v.shape[0])) else q_slice_fn(v, q0_i, q1_i, mesh_xy)

        return _slice_only
    prog = _coulomb_keep_mask_program(mesh_xy, q1_i - q0_i)
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    keep_x = basis.packed_roundtrip_keep_mask(px)
    keep_y = basis.packed_roundtrip_keep_mask(py)

    def pack_v(v):
        from common.collectives import device_put_process_local_cached
        mx = device_put_process_local_cached(keep_x, NamedSharding(mesh_xy, P("x")))
        my = device_put_process_local_cached(keep_y, NamedSharding(mesh_xy, P("y")))
        q0_dev = device_put_process_local_cached(np.int32(q0_i), NamedSharding(mesh_xy, P()))
        return prog(v, q0_dev, mx, my)

    return pack_v


def _packed_v(mesh_xy, n_q, n_packed, real=False):
    """The abstract packed V of ``n_q`` parents, as ``_coulomb_roots`` hands it to H = V^(1/2)."""
    return jax.ShapeDtypeStruct((int(n_q), int(n_packed), int(n_packed)),
                                jnp.float64 if real else jnp.complex128,
                                sharding=NamedSharding(mesh_xy, P(None, "x", "y")))


def coulomb_is_real(resource, n_q, mesh_xy) -> bool:
    """Whether the bank has one q and its V, on the devices, is real to rounding (real pair densities).

    Its root is then real: a quarter of the flops for the root, half for every product with it.
    """
    from .band_tail_algebra import real_matrices
    from .v_source import VSource
    if int(n_q) != 1 or resource is None or resource.get("path") is not None:
        return False
    held = _rb_attr("_COULOMB_OPERATORS", _COULOMB_OPERATORS).get(resource.get("operator"))
    v = None if held is None else VSource.of(held).source
    return (isinstance(v, jax.Array) and not v.is_deleted() and v.ndim == 3 and int(v.shape[0]) == 1
            and bool(real_matrices(v, mesh_xy, 1e-12).all()))


def compile_coulomb_roots_ahead(meta, config, mesh_xy, n_q):
    """Submit H = V^(1/2) of the parents (0, n_q) to a helper thread's compile."""
    prewarm_fn = _rb_attr("_prewarm_response_imports")
    if prewarm_fn is not None:
        prewarm_fn()
    from distrib_la import mesh_platform
    from common.gpu_utils import device_budget_bytes, shared_device_room
    from lxkit import memory
    basis = meta.mu_basis
    plat = str(mesh_platform(mesh_xy)).upper()
    if plat != "CPU":
        from lxkit import memory as _lx_mem
        from .screening import tangential_coulomb_roots_resident_peak
        ranks = max(1, int(mesh_xy.shape["x"]) * int(mesh_xy.shape["y"]))
        budget = float(device_budget_bytes())
        ctx_b = float(_lx_mem.contexts().at(ranks)) if ranks > 1 else 0.0
        _, qm_bytes, root_peak = tangential_coulomb_roots_resident_peak(
            n_mu=int(basis.n_packed), n_q=int(n_q), ranks=ranks,
            F_bytes=0.0, lu_ws_bytes=0.0, contexts_bytes=ctx_b,
            budget_bytes=budget,
        )
        plan = getattr(meta, "host_staging_plan", None)
        if (
            (plan is not None and getattr(plan, "mode", None) == "host_staged")
            or (budget > 0.0 and (root_peak > 0.90 * budget or qm_bytes > 0.45 * budget))
        ):
            return
    room = shared_device_room("tangential bank Coulomb root eigh")
    if getattr(meta, "tangential_capacity", None) is not None:
        layout = _rb_attr("dense_layout")(meta, config, mesh_xy, basis.n_packed)
    else:
        whole = _WHOLE_PARENT_MATRICES * 16 * int(basis.n_packed) * int(basis.n_packed)
        if int(mesh_xy.size) > 1 and (memory.force_distributed_la() or whole > int(room) // 2):
            layout = "distributed"
        else:
            layout = "local"
    coul_alg_fn = _rb_attr("_coulomb_algebra", _coulomb_algebra)
    compiled_fn = _rb_attr("_compiled")
    kernel = coul_alg_fn(mesh_xy, basis.n_packed, basis.n_logical, layout, room, nb=n_q)
    if (
        getattr(kernel, "dense_layout", layout) == "local"
        and int(mesh_xy.size) > 1
        and _coulomb_local_floor_bytes(
            kernel, n_q, basis.n_packed, np.complex128, mesh_xy,
        ) > max(0, int(room))
    ):
        kernel = coul_alg_fn(mesh_xy, basis.n_packed, basis.n_logical, "distributed", room, nb=n_q)
    compiled_fn(kernel, (_packed_v(mesh_xy, n_q, basis.n_packed),), ahead=True)


def _coulomb_roots(
    meta, basis, resource, layout, mesh_xy, q_span, execute, *,
    stage_plan: _stage_plan_mod.StagePlan | None = None,
    room_bytes: int | None = None,
):
    """The PSD roots of the q span of V through the service plan."""
    from file_io.slab_io import SlabIO
    compiled_fn = _rb_attr("_compiled")
    reserve_fn = _rb_attr("_reserve")
    q_slice_fn = _rb_attr("_q_span_slice")
    coul_alg_fn = _rb_attr("_coulomb_algebra", _coulomb_algebra)
    select_fn = _rb_attr("_select_coulomb_program", _select_coulomb_program)
    ops_d = _rb_attr("_COULOMB_OPERATORS", _COULOMB_OPERATORS)

    shape = (q_span[1] - q_span[0], basis.n_canonical, basis.n_canonical)
    spec = P(None, "x", "y")
    room = _bucket_coulomb_eigh_room(
        "tangential bank Coulomb root eigh",
        mesh_xy,
        stage_plan=stage_plan,
        room_bytes=room_bytes,
    )
    kernel = coul_alg_fn(mesh_xy, basis.n_packed, basis.n_logical, layout, room, nb=shape[0])
    if (
        getattr(kernel, "dense_layout", layout) == "local"
        and int(mesh_xy.size) > 1
        and _coulomb_local_floor_bytes(
            kernel, shape[0], basis.n_packed, np.complex128, mesh_xy,
        ) > max(0, int(room))
    ):
        kernel = coul_alg_fn(mesh_xy, basis.n_packed, basis.n_logical, "distributed", room, nb=shape[0])
    real = coulomb_is_real(resource, shape[0], mesh_xy)
    compiled_fn(kernel, (_packed_v(mesh_xy, shape[0], basis.n_packed, real),), ahead=True)
    if resource.get("path") is None:
        from .v_source import VSource
        values = VSource.of(ops_d[resource["operator"]]).source
        q0, q1 = int(q_span[0]), int(q_span[1])
        local_v = int(np.prod(values.sharding.shard_shape(values.shape), dtype=np.int64)) * int(values.dtype.itemsize)
        if basis.n_packed <= basis.n_canonical and q0 == 0 and q1 == int(values.shape[0]):
            reserve_fn(meta, "coulomb_read_pack", local_v, 0)
            v = values
        elif basis.n_packed <= basis.n_canonical:
            out_bytes = (local_v * (q1 - q0)) // max(1, int(values.shape[0]))
            reserve_fn(meta, "coulomb_read_pack", local_v, out_bytes)
            v = q_slice_fn(values, q0, q1, mesh_xy)
        else:
            from common.collectives import device_put_process_local_cached
            px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
            mx = device_put_process_local_cached(
                basis.packed_roundtrip_keep_mask(px), NamedSharding(mesh_xy, P("x")))
            my = device_put_process_local_cached(
                basis.packed_roundtrip_keep_mask(py), NamedSharding(mesh_xy, P("y")))
            q0_dev = device_put_process_local_cached(np.int32(q0), NamedSharding(mesh_xy, P()))
            mask_prog = _coulomb_keep_mask_kernel(mesh_xy, q1 - q0)
            exe_m = compiled_fn(mask_prog, (values, q0_dev, mx, my))
            memory = exe_m.memory_analysis()
            reserve_fn(meta, "coulomb_read_pack", memory.argument_size_in_bytes,
                       memory.output_size_in_bytes + memory.temp_size_in_bytes)
            v = exe_m(values, q0_dev, mx, my)
    else:
        abstract = jax.ShapeDtypeStruct(shape, jnp.complex128,
                                       sharding=NamedSharding(mesh_xy, spec))
        compiled = compiled_fn(_coulomb_pack(basis, mesh_xy), (abstract,))
        memory = compiled.memory_analysis()
        reserve_fn(meta, "coulomb_read_pack", memory.argument_size_in_bytes,
                   memory.output_size_in_bytes + memory.temp_size_in_bytes)
        with SlabIO(resource["path"], mode="r", mesh=mesh_xy) as io:
            canonical = io.read_slab(resource["dataset"], shape=shape,
                offset=(q_span[0], 0, 0), partition_spec=spec)
            v = compiled(canonical)
        del canonical
    if real:
        from .band_tail_algebra import in_field
        v = in_field(v, mesh_xy, real=True)
    with timing.section("bank.plan.coulomb_roots"):
        kernel = select_fn(kernel, v, mesh_xy=mesh_xy,
                           n_logical=basis.n_logical, layout=layout, room=room)
    h, hi, negative, ranks = execute(kernel, (v,), "coulomb_sqrt")
    if bool(negative):
        raise ValueError("GATE response_coulomb_psd: resolved negative eigenvalue")
    if real:                                              # stored complex, as for any other q
        h, hi = in_field(h, mesh_xy, real=False), in_field(hi, mesh_xy, real=False)
    return h, hi, np.asarray(ranks).tolist()


def photon_bare_operator(wfns, wfns_transverse, meta, *, path, mu_bases, layout, mesh_xy):
    """Read authenticated raw-parent photon V through its sole packing owner."""
    from common.collectives import restore_from_host, spill_to_host
    from .v_q_bispinor import ResidentBispinorV

    pv_cache = _rb_attr("_PHOTON_V_HOST", _PHOTON_V_HOST)
    read_fn = _rb_attr("_read_photon_bare_operator", _read_photon_bare_operator)
    plans = (wfns.green_parent.plan, wfns_transverse.green_parent.plan)
    generation = ((path.label, path.generation) if isinstance(path, ResidentBispinorV)
                  else (lambda st: (int(st.st_size), int(st.st_mtime_ns)))(os.stat(path)))
    bases = hashlib.sha256(b"".join(
        np.asarray(b.canonical_indices, dtype="<i4").tobytes()
        + (np.asarray(b.lattice, dtype="<i8").tobytes()
           if getattr(b, "lattice", None) is not None else b"")
        + str(int(b.n_packed)).encode()
        for b in mu_bases)).hexdigest()
    key = (str(path), *generation, layout, mesh_xy, bases,
           tuple(int(q) for q in plans[0].sym.q_irr_full_idx))
    held = pv_cache.get(key)
    if held is None:
        from common.gpu_utils import record_host_hold
        value = read_fn(path, plans, mu_bases, layout, mesh_xy)
        pv_cache.clear()
        record_host_hold("packed photon V (photon_bare_operator)",
                         sum(s.data.nbytes for s in value.addressable_shards))
        held = pv_cache[key] = spill_to_host(value, delete=True)
    return restore_from_host(held)


def _read_photon_bare_operator(path, plans, mu_bases, layout, mesh_xy):
    """The packed photon V read from the V file (:func:`photon_bare_operator`)."""
    from file_io.restart_bundle import BispinorVqReader
    from .photon_layout import pack_photon_operator
    from .v_q_bispinor import ZERO_TILES
    nq = len(plans[0].sym.q_irr_full_idx)
    with BispinorVqReader(path, mesh_xy, mu_bases=mu_bases, family_plans=plans) as reader:
        if reader.n_q_total != nq:
            raise ValueError("GATE photon_bank_coulomb: parent census differs")

        def block(a, b):
            if (a, b) in ZERO_TILES:
                return None
            value = reader.get_tile(a, b)
            left, right = mu_bases[int(a != 0)], mu_bases[int(b != 0)]
            if left is right:
                return left.unpack_operator(value, spec=P(None, "x", "y"))
            value = left.unpack_axis(value, 1, spec=P(None, "x", "y"))
            return right.unpack_axis(value, 2, spec=P(None, "x", "y"))

        return pack_photon_operator(block, nq, layout, mesh_xy)


class _CoulombRootHolder:
    """Explicit state machine managing Coulomb roots across multi-group sample sweeps.

    Replaces the 6 coupled closures previously nested inside
    ``_produce_sample_bank_impl``.

    Invariants:
    - Under ``dyson_is_local == False`` with ``G >= 2`` streamed groups:
      tracks the single canonical ``_face_spill`` separately from transient
      restored GPU ``_face_gpu``; ``vacate_for_chi0()`` reuses ``_face_spill``
      (deleting ``_face_gpu`` directly with zero D2H re-spill and zero duplicate
      2x ``HostSpill``).
    - Under ``dyson_is_local == True`` (including ``certify_trim == True``):
      runs optional ``on_face_roots`` (e.g. one-time TRIM root gauge check) while
      face roots are already live on GPU, places batch spans into ``_held_spans``,
      and immediately spills/evicts face roots so Group 1 never holds 2x on GPU
      simultaneously. Across Groups ``2..G``, each placed span is spilled at most
      once into ``_held_span_spills`` and restored once per group (zero per-sample
      full-``(n_q, n, n)`` ``restore_from_host`` thrash).
    - Under ``vertex is not None`` (photon) or ``roots_staged == True``:
      never spills or duplicates; ``vacate_for_chi0()`` is a no-op.
    """

    def __init__(
        self,
        *,
        meta,
        config,
        bank_io,
        mesh_xy,
        n_q: int,
        n: int,
        dyson,
        dyson_is_local: bool,
        vertex=None,
        wfns=None,
        stage_plan=None,
        certify_trim: bool = False,
        tr_odd_census: bool = False,
        execute=None,
        coulomb_batch_fn=None,
        spill_cache_fn=None,
        predict_staged_fn=None,
        q_span_slice_fn=None,
    ):
        self.meta = meta
        self.config = config
        self.bank_io = bank_io
        self.mesh_xy = mesh_xy
        self.n_q = int(n_q)
        self.n = int(n)
        self.dyson = dyson
        self.dyson_is_local = bool(dyson_is_local)
        self.vertex = vertex
        self.wfns = wfns
        self.stage_plan = stage_plan
        self.certify_trim = bool(certify_trim)
        self.tr_odd_census = bool(tr_odd_census)
        self.execute = execute
        self._coulomb_batch_fn = coulomb_batch_fn
        self._spill_cache_fn = spill_cache_fn
        self._predict_staged_fn = predict_staged_fn
        self._q_span_slice_fn = q_span_slice_fn

        self._photon_v = bank_io["photon_v"] if vertex is not None else None
        self._staged_source = None
        self._face_gpu = None
        self._face_spill = None
        self._loaded = vertex is not None
        self._held_spans: dict[tuple[int, int, int], object] = {}
        self._held_span_spills: dict[tuple[int, int, int], object] = {}
        self._span_aliases_face: set[tuple[int, int, int]] = set()
        self._multi_span: bool = False
        self.roots_staged = False
        self._predicted_staged_tier: str | None = None
        # Pin the bank's registered bare-V operator for the active bank scope so
        # asynchronous 1-rank cyclic GC cannot drop a weakref entry mid-digest/rooting.
        _coul_res = bank_io.get("coulomb") if isinstance(bank_io, dict) else None
        _op_tok = _coul_res.get("operator") if (vertex is None and isinstance(_coul_res, dict)) else None
        self._pinned_operator_token = _op_tok
        self._pinned_operator = (
            _rb_attr("_COULOMB_OPERATORS", _COULOMB_OPERATORS).get(_op_tok)
            if _op_tok is not None else None
        )
        _LIVE_ROOT_HOLDERS.add(self)

        if vertex is None:
            spill_fn = self._spill_cache_fn or _rb_attr("_spill_coulomb_cache_gpu", _spill_coulomb_cache_gpu)
            predict_fn = self._predict_staged_fn or _rb_attr("_predict_roots_staged", _predict_roots_staged)
            spill_fn(keep_sqrt=False)
            self.roots_staged = bool(
                predict_fn(meta, config, bank_io, mesh_xy, (0, self.n_q), wfns=wfns)
            )
            if self.roots_staged:
                from common import collectives as _coll
                from distrib_la import mesh_platform as _mp_coul
                pol = _coll.disk_q_spill_policy()
                tpin = _coll.tier_pin_policy()
                if pol == "on":
                    self._predicted_staged_tier = "disk"
                elif pol == "off" or tpin in ("gpu", "host"):
                    self._predicted_staged_tier = "host"
                else:
                    is_cpu_c = str(_mp_coul(mesh_xy)).upper() == "CPU"
                    if is_cpu_c:
                        self._predicted_staged_tier = "host"
                    elif stage_plan is not None and getattr(stage_plan, "host_budget_bytes", 0) > 0:
                        ranks_c = max(1, int(mesh_xy.size))
                        qm_c = 2.0 * float(self.n_q) * float(16 * self.n * self.n // ranks_c)
                        hcap_c = float(_stage_plan_mod.resolve_host_budget(
                            "response_bank.coulomb_roots_host",
                            stage_plan=stage_plan,
                            host_fraction=0.50,
                        ))
                        self._predicted_staged_tier = (
                            "disk" if _coll.should_use_disk_q_spill(
                                qm_bytes=qm_c, host_budget_bytes=hcap_c, is_cpu=False,
                            ) else "host"
                        )
                    else:
                        self._predicted_staged_tier = "host"

    @property
    def tier(self) -> str:
        """Residency tier of the Coulomb roots (``'device'``, ``'host'``, or ``'disk'``)."""
        if self._photon_v is not None:
            return "device"
        if self.roots_staged:
            if self._staged_source is not None:
                src_tier = getattr(self._staged_source, "tier", None)
                if src_tier in ("device", "host", "disk"):
                    return str(src_tier)
            ck = self._cache_key()
            if ck is not None:
                cent = self._coulomb_roots_cache().get(ck)
                if cent is not None:
                    cand = cent[0] if cent[0] is not None else cent[1]
                    if cand is not None:
                        c_tier = getattr(cand, "tier", None)
                        if c_tier in ("device", "host", "disk"):
                            return str(c_tier)
                        from common import collectives as _coll
                        if _coll.is_disk_spill(cand):
                            return "disk"
                        if _coll.is_host_spill(cand):
                            return "host"
            if self._predicted_staged_tier in ("host", "disk"):
                return str(self._predicted_staged_tier)
            from common import collectives as _coll
            return "disk" if _coll.disk_q_spill_policy() == "on" else "host"
        if self._is_live_array(self._face_gpu):
            return "device"
        if self._is_live_spill(self._face_spill):
            from common import collectives as _coll
            return "disk" if _coll.is_disk_spill(self._face_spill) else "host"
        return "device"

    @property
    def roots(self):
        if self._photon_v is not None:
            return self._photon_v
        if self.roots_staged:
            return self._staged_source
        if self._face_gpu is not None:
            return self._face_gpu
        return self._face_spill

    @property
    def held(self):
        if self._photon_v is not None:
            return self._photon_v
        if self.roots_staged:
            return self._staged_source
        for val in self._held_spans.values():
            if val is not None:
                return val
        return self._face_gpu

    def _coulomb_roots_cache(self) -> dict:
        return _rb_attr("_COULOMB_ROOTS", _COULOMB_ROOTS)

    def _cache_key(self):
        resource = self.bank_io.get("coulomb") if isinstance(self.bank_io, dict) else None
        if not isinstance(resource, dict):
            return None
        token = resource.get("operator")
        basis = getattr(self.meta, "mu_basis", None)
        if token is None or basis is None:
            return None
        return (token, (0, self.n_q), basis.n_packed, basis.n_logical, basis, self.mesh_xy)

    def _q_slice(self, arr, q0: int, q1: int):
        fn = self._q_span_slice_fn or _rb_attr("_q_span_slice")
        return fn(arr, q0, q1, self.mesh_xy)

    @staticmethod
    def _is_live_array(obj) -> bool:
        return isinstance(obj, jax.Array) and not obj.is_deleted()

    @staticmethod
    def _is_live_spill(obj) -> bool:
        from common import collectives as _coll
        return obj is not None and _coll.is_host_spill(obj) and not obj.is_deleted()

    def _delete_if_unowned_gpu(self, arr) -> None:
        from common import collectives as _coll
        if not self._is_live_array(arr) or arr is self._photon_v:
            return
        if any(cent[0] is arr for cent in self._coulomb_roots_cache().values()):
            return
        _coll.release_host_spill(arr)

    def abstract_dyson_roots(self):
        if self.vertex is not None:
            return self._photon_v, self._photon_v
        if self.roots_staged:
            return None, None
        face_sh = NamedSharding(self.mesh_xy, P(None, "x", "y"))
        r_abs = jax.ShapeDtypeStruct((self.n_q, self.n, self.n), jnp.complex128, sharding=face_sh)
        if self.dyson_is_local:
            p_dev = int(self.mesh_xy.size)
            bp = -(-self.n_q // p_dev) * p_dev
            h_abs = jax.ShapeDtypeStruct(
                (bp, self.n, self.n), jnp.complex128,
                sharding=NamedSharding(self.mesh_xy, P(("x", "y"), None, None)),
            )
        else:
            h_abs = r_abs
        return r_abs, h_abs

    def spill_face_roots(self) -> None:
        """Evict full face roots from GPU, creating at most one canonical ``HostSpill``."""
        if self.vertex is not None or self.roots_staged or self._face_gpu is None:
            return
        from common import collectives as _coll
        gpu_arr = self._face_gpu
        self._face_gpu = None
        if self._is_live_spill(self._face_spill):
            self._delete_if_unowned_gpu(gpu_arr)
            return
        if not self._is_live_array(gpu_arr):
            return
        spilled = _coll.spill_to_host(gpu_arr, delete=True)
        roots_cache = self._coulomb_roots_cache()
        for ck, cent in list(roots_cache.items()):
            if cent[0] is gpu_arr:
                roots_cache[ck] = (spilled, cent[1], cent[2])
        spill_fn = self._spill_cache_fn or _rb_attr("_spill_coulomb_cache_gpu", _spill_coulomb_cache_gpu)
        spill_fn(keep_sqrt=True)
        self._face_spill = spilled

    def get_face_root_span(self, q0: int, q1: int):
        """Return ``(face_roots_slice, owned_by_caller)`` for ``[q0, q1)``."""
        from common import collectives as _coll
        if self._photon_v is not None:
            if q0 == 0 and q1 == self.n_q:
                return self._photon_v, False
            return self._q_slice(self._photon_v, q0, q1), True
        if self._is_live_array(self._face_gpu):
            h_base, restored = self._face_gpu, False
        elif self._is_live_spill(self._face_spill):
            h_base, restored = _coll.restore_from_host(self._face_spill, consume=False), True
        else:
            raise RuntimeError("GATE response_coulomb_state: face roots unavailable")
        if q0 == 0 and q1 == self.n_q:
            return h_base, restored
        sl = self._q_slice(h_base, q0, q1)
        if restored:
            _coll.release_host_spill(h_base)
        return sl, True

    def _evict_other_held_spans(self, keep_key: tuple[int, int, int]) -> None:
        """Release GPU buffers of other held spans so multi-span holds at most 1 span on GPU."""
        for k, v in list(self._held_spans.items()):
            if k == keep_key:
                continue
            if self._is_live_array(v) and v is not self._face_gpu:
                self._delete_if_unowned_gpu(v)
            self._held_spans[k] = None

    def get_held_span(self, q0: int, q1: int, pad_to: int | None = None):
        """Return placed roots for ``[q0, q1)`` (padded to ``pad_to``), cached per span on local Dyson."""
        from common import collectives as _coll
        nb_sp = int(q1 - q0)
        eff_w = nb_sp if pad_to is None else max(nb_sp, int(pad_to))
        key = (int(q0), int(q1), eff_w)
        cached = self._held_spans.get(key)
        if self._is_live_array(cached):
            return cached
        if self._multi_span:
            self._evict_other_held_spans(key)
        spilled_span = self._held_span_spills.get(key)
        if self._is_live_spill(spilled_span):
            restored = _coll.restore_from_host(spilled_span, consume=False)
            self._held_spans[key] = restored
            return restored
        h_sp, owned = self.get_face_root_span(q0, q1)
        try:
            if eff_w > nb_sp:
                from .w_dyson import _pad_zero_q_program
                h_pad = _pad_zero_q_program(self.mesh_xy, eff_w - nb_sp)(h_sp)
                if owned:
                    _coll.release_host_spill(h_sp)
                h_sp, owned = h_pad, True
            placed = self.dyson.place(h_sp)
            if owned and placed is not h_sp:
                _coll.release_host_spill(h_sp)
        except BaseException:
            if owned:
                _coll.release_host_spill(h_sp)
            raise
        if self.dyson_is_local:
            self._held_spans[key] = placed
            if q0 == 0 and q1 == self.n_q and eff_w == self.n_q and placed is h_sp:
                self._span_aliases_face.add(key)
        return placed

    def ensure_for_dyson(
        self, planned_spans=(), *, on_face_roots=None, room_bytes: int | None = None,
    ) -> None:
        """Load or restore Coulomb roots after chi0 without holding duplicate GPU copies."""
        if self.vertex is not None:
            return
        from common import collectives as _coll
        from .v_source import is_v_source
        if not self._loaded:
            batch_fn = self._coulomb_batch_fn or _rb_attr("_coulomb_batch", _coulomb_batch)
            spill_fn = self._spill_cache_fn or _rb_attr("_spill_coulomb_cache_gpu", _spill_coulomb_cache_gpu)
            eff_stage_plan = self.stage_plan
            if room_bytes is not None:
                _rb_eff = max(0, int(room_bytes))
                if eff_stage_plan is not None:
                    eff_stage_plan = eff_stage_plan.with_updates(entry_room_bytes=_rb_eff)
            elif eff_stage_plan is not None:
                # Refresh agreed live room once before Coulomb root allocation so
                # post-chi0 resident allocations (e.g. raw_group) are visible here.
                from lxkit import memory as _lx_m
                if "budget" in _lx_m.run():
                    _live_r = max(0, int(_lx_m.room(bucketed=False)))
                    eff_stage_plan = eff_stage_plan.with_updates(entry_room_bytes=_live_r)
            _batch_kw = dict(
                allow_staged=True, need_inv=False, cache_inv=True, wfns=self.wfns,
                stage_plan=eff_stage_plan,
            )
            if room_bytes is not None and eff_stage_plan is None:
                _batch_kw["room_bytes"] = max(0, int(room_bytes))
            h_loaded, inverse, _ = batch_fn(
                self.meta, self.config, self.bank_io, self.mesh_xy, (0, self.n_q), self.execute,
                **_batch_kw,
            )
            del inverse
            self.roots_staged = bool(is_v_source(h_loaded) and not h_loaded.is_resident)
            spill_fn(keep_sqrt=True)
            self._loaded = True
            if self.roots_staged:
                self._staged_source = h_loaded
                return
            if _coll.is_host_spill(h_loaded):
                self._face_spill = h_loaded
                self._face_gpu = _coll.restore_from_host(h_loaded, consume=False)
            else:
                self._face_gpu = h_loaded
                ck = self._cache_key()
                if ck is not None:
                    cent = self._coulomb_roots_cache().get(ck)
                    if cent is not None and self._is_live_spill(cent[0]):
                        self._face_spill = cent[0]
            if on_face_roots is not None and self._is_live_array(self._face_gpu):
                on_face_roots(self._face_gpu)
            if (self.dyson_is_local and self.dyson.pair("batch") is not None
                    and not self.tr_odd_census):
                spans_to_place = (
                    list(dict.fromkeys(planned_spans)) if planned_spans
                    else [(0, self.n_q, self.n_q)]
                )
                if len(spans_to_place) > 1:
                    # Multi-span local Dyson: evict _face_gpu to _face_spill first and
                    # materialize spans lazily in get_held_span (<= 1 span on GPU at a
                    # time, zero duplicate span HostSpills) instead of pre-placing all
                    # spans concurrently while _face_gpu is still resident.
                    self._multi_span = True
                    self.spill_face_roots()
                else:
                    q0, q1, pw = spans_to_place[0]
                    self.get_held_span(q0, q1, pw)
                    if not any(v is self._face_gpu for v in self._held_spans.values()):
                        self.spill_face_roots()
        elif not self.roots_staged and not self.dyson_is_local:
            if not self._is_live_array(self._face_gpu) and self._is_live_spill(self._face_spill):
                self._face_gpu = _coll.restore_from_host(self._face_spill, consume=False)

    def vacate_for_chi0(self) -> None:
        """Spill or drop live GPU roots and batch spans before subsequent groups' chi0."""
        if self.vertex is not None or self.roots_staged:
            return
        from common import collectives as _coll
        if self._multi_span:
            self.spill_face_roots()
            for k, v in list(self._held_spans.items()):
                if self._is_live_array(v) and v is not self._face_gpu:
                    self._delete_if_unowned_gpu(v)
                self._held_spans[k] = None
            return
        for k, v in list(self._held_spans.items()):
            if not self._is_live_array(v):
                self._held_spans[k] = None
                continue
            if v is self._face_gpu:
                self._held_spans[k] = None
                continue
            if k in self._span_aliases_face and self._is_live_spill(self._face_spill):
                self._delete_if_unowned_gpu(v)
                self._held_spans[k] = None
                continue
            if self._is_live_spill(self._held_span_spills.get(k)):
                _coll.release_host_spill(v)
                self._held_spans[k] = None
                continue
            self._held_span_spills[k] = _coll.spill_to_host(v, delete=True)
            self._held_spans[k] = None
        self.spill_face_roots()

    def release_held_spans(self) -> None:
        """Release span buffers/spills and any transient non-cached GPU face copy."""
        from common import collectives as _coll
        self._pinned_operator = None
        self._pinned_operator_token = None
        for v in list(self._held_spans.values()):
            if v is not None and v is not self._photon_v and v is not self._face_gpu:
                self._delete_if_unowned_gpu(v)
        self._held_spans.clear()
        face_sp = self._face_spill
        self._face_spill = None
        span_spills = list(self._held_span_spills.values())
        self._held_span_spills.clear()
        self._span_aliases_face.clear()
        roots_cache = self._coulomb_roots_cache()
        for sp in span_spills:
            if sp is None or sp is face_sp:
                continue
            still_cached = any(
                cent[0] is sp or cent[1] is sp
                for cent in roots_cache.values()
            )
            if not still_cached and not _is_pinned_by_root_holder(sp):
                _coll.release_host_spill(sp)
        if self._face_gpu is not None and self._is_live_spill(face_sp):
            self._delete_if_unowned_gpu(self._face_gpu)
            self._face_gpu = None
        if self._staged_source is not None:
            staged = self._staged_source
            self._staged_source = None
            still_cached = any(
                cent[0] is staged or cent[1] is staged
                for cent in roots_cache.values()
            )
            if not still_cached and not _is_pinned_by_root_holder(staged):
                q_store.release_non_resident(staged)
        if self._is_live_spill(face_sp):
            still_cached = any(
                cent[0] is face_sp or cent[1] is face_sp
                for cent in roots_cache.values()
            )
            if not still_cached and not _is_pinned_by_root_holder(face_sp):
                _coll.release_host_spill(face_sp)
