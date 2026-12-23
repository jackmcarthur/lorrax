"""Coulomb-coloured probes of the pair-density space for the refinement objective.

Estimates ``tr[(1 - Pi_q) V_q]`` (``V_q = Z_q^dag v_q Z_q``) via probe fields
``w_p(r) = sum_G xi[q, p, G] exp(2 pi i (q + G) . r)`` with covariance ``diag(v_q(G))``:
couplings ``c_p[P] = <rho_P | w_p>`` satisfy ``E[sum_p c_p c_p^dag] = V_q`` (Eqs. 6-7).
"""
from __future__ import annotations

from functools import lru_cache
import sys
import threading
import types
from typing import Callable, NamedTuple
import weakref

import jax
from jax import lax, shard_map
from jax.experimental import io_callback
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec
import numpy as np

from common.collectives import (
    device_put_process_local, device_put_process_local_cached,
    ordered_psum_scatter, put_local_device_shards,
)
from common.sphere_fft import SphereBoxPlan

RIDGE_REL, _G_PACK_OFF, _STREAM = 1e-9, np.int64(1 << 20), 777
_BATCH_BYTES, _BLOCK_BYTES, _SHARDED_STAGE_BYTES = 5_000_000_000, 12e9, 256 << 20
_SHARDED_CPART_BYTES, _SHARDED_UPDATE_GATHER_BYTES = 256 << 20, 64 << 20
_W_HOIST_HBM_FRACTION, _UL_HOIST_HBM_FRACTION, _UL_BLK_HOIST_HBM_FRACTION = 0.15, 0.20, 0.15
_CL_DEV_HBM_FRACTION, _CR_DEV_HBM_FRACTION = 0.10, 0.15

class RefineProblem(NamedTuple):
    """Everything the refinement objective & probes need besides the points (``n_k`` k, ``n_q`` q, ``P`` probes).

    Notes
    -----
    ``read_psi_G(ki)`` may be invoked concurrently across local devices outside
    ``cache_lock`` (both for distinct ``ki`` under ``local_cache`` and across
    sharded ``k`` partitions), so callers must supply a thread-safe reader.
    """
    read_psi_G: Callable[[int], np.ndarray]
    miller: np.ndarray
    live: np.ndarray
    kpts: np.ndarray
    kq: np.ndarray
    couplings: object
    q_weight: np.ndarray
    left: tuple
    right: tuple
    n_occ: int
    ridge_rel: float = RIDGE_REL
    sym_group: tuple | None = None
    energies: np.ndarray | None = None
    k_hint: tuple | None = None
    trs_allowed: bool = False
    q_vertex: np.ndarray | None = None

class RefineValue(NamedTuple):
    """``value`` J (Eq. 5), ``j_v`` (Eq. 3), ``j_x`` (Eq. 4), ``grad (N, 3) float64``, optional ``band_caps``."""
    value: float
    j_v: float
    j_x: float
    grad: np.ndarray
    band_caps: np.ndarray | None = None

# ── Module caches & safe weakref / HBM lifecycle helpers ─────────────────────────────────────────────────────────────
_PSI_SHAPE_CACHE: dict = {}
_RESIDENT: dict = {}
_RESIDENT_K: dict = {}
_KERNEL: dict = {}               # 1-slot: compiled projection program
_PROBE_C_CACHE: dict = {}        # 1-slot: cached device-resident (cr_arg, cl_arg)
_PROBE_TBL_CACHE: dict = {}      # 1-slot: cached device probe index tables
_SLICE_Q_CACHE: dict = {}        # bounded jitted slice c_pad[:nq] when nq % n_dev != 0 and keep_padded=False
_SHARDED_PROBE_CACHE: dict = {}  # bounded compiled kernels for lockstep ShardedCarriedBands probe projection
_IO_FETCH_SLOTS: dict[int, Callable[[int], np.ndarray]] = {}
_IO_SLOT_LOCK = threading.Lock()

def _make_ref(obj):
    if isinstance(obj, types.MethodType):
        return weakref.WeakMethod(obj)
    try:
        return weakref.ref(obj)
    except TypeError:
        return lambda _o=obj: _o

def _same_obj(ref, obj) -> bool:
    cur = ref()
    if cur is None:
        return False
    if isinstance(obj, types.MethodType):
        return isinstance(cur, types.MethodType) and cur.__self__ is obj.__self__ and cur.__func__ is obj.__func__
    return cur is obj

def _iter_arrays(obj):
    if isinstance(obj, jax.Array):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _iter_arrays(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _iter_arrays(v)

def _safe_delete(*objs, skip=()) -> None:
    """Delete owned ``jax.Array`` buffers (including nested containers), skipping aliases in ``skip``."""
    for arr in _iter_arrays(objs):
        if not any(arr is s for s in skip) and not arr.is_deleted():
            arr.delete()

def _delete_cache_arrays(caches, *, keep=()) -> None:
    """Delete unique ``jax.Array`` buffers inside ``caches``, preserving any aliased array in ``keep``."""
    kept = list(_iter_arrays(keep))
    seen: list = []
    for arr in _iter_arrays(caches):
        if not any(arr is x for x in seen):
            seen.append(arr)
            if not any(arr is k for k in kept) and not arr.is_deleted():
                arr.delete()

def _sharded_cached(key, build):
    if key in _SHARDED_PROBE_CACHE:
        return _SHARDED_PROBE_CACHE[key]
    if len(_SHARDED_PROBE_CACHE) >= 64:
        _SHARDED_PROBE_CACHE.clear()
    val = _SHARDED_PROBE_CACHE[key] = build()
    return val

def _jitted_smap(mesh, fn, in_specs, out_specs, *, donate=()):
    return jax.jit(shard_map(fn, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False), donate_argnums=donate)

# ── Small host & mesh utilities ──────────────────────────────────────────────────────────────────────────────────────
def _ceil_split(total: int, cap: float) -> tuple[int, int]:
    c = max(1, min(int(total), int(cap)))
    n = -(-int(total) // c)
    return -(-int(total) // n), n

def _pack_g_int64(g_arr):
    g = np.asarray(g_arr, dtype=np.int64)
    return ((g[:, 0] + _G_PACK_OFF) << np.int64(42)) | ((g[:, 1] + _G_PACK_OFF) << np.int64(21)) | (g[:, 2] + _G_PACK_OFF)

def _g_bounds_from_miller(miller, live) -> tuple[int, int, int]:
    safe = np.where(np.asarray(live, bool)[..., None], np.asarray(miller, np.int64), 0)
    return (0, 0, 0) if safe.size == 0 else tuple(int(x) for x in np.abs(safe).reshape(-1, 3).max(axis=0))

def _rank_hbm_budget_bytes(mesh) -> int:
    """Collectively agreed per-device HBM/RAM budget in bytes (CUDA, ROCm, and CPU)."""
    from common.collectives import all_gather_processes
    from common.gpu_utils import device_budget_bytes, get_host_memory_total_gb

    explicit = int(device_budget_bytes() or 0)
    devs = [d for d in mesh.devices.flat if d.process_index == jax.process_index()] or list(jax.local_devices())
    limits = []
    for d in devs:
        stats = (d.memory_stats() or {}) if hasattr(d, "memory_stats") else {}
        lim = int(stats.get("bytes_limit") or 0)
        if lim > 0:
            limits.append(lim)
    if explicit > 0:
        local_lim = min(explicit, min(limits)) if limits else explicit
    elif limits:
        local_lim = min(limits)
    else:
        host_gb = float(get_host_memory_total_gb() or 0.0)
        local_lim = int(host_gb * 1e9) // max(1, len(devs)) if host_gb > 0.0 else (1 << 34)
    return max(1, int(np.min(np.asarray(all_gather_processes(np.array([float(local_lim)], dtype=np.float64)), dtype=np.float64))))

def _smooth_box(n: int) -> int:
    n = max(1, int(n))
    while True:
        m = n
        for p in (2, 3, 5, 7):
            while m % p == 0:
                m //= p
        if m == 1:
            return n
        n += 1

def _pad0_np(a: np.ndarray, pad: int) -> np.ndarray:
    return a if not pad else np.pad(a, ((0, pad),) + ((0, 0),) * (a.ndim - 1))

def k_minus_q(kq) -> np.ndarray:
    """``kinv (n_q, n_k) int32``, ``kinv[q, k]`` = index of ``k - q`` (``kq[q, kinv[q, k]] == k``)."""
    kq = np.asarray(kq, np.int64)
    kinv = np.argsort(kq, axis=1)
    if not np.array_equal(np.take_along_axis(kq, kinv, axis=1), np.broadcast_to(np.arange(kq.shape[1]), kq.shape)):
        bad = int(np.flatnonzero([len(set(r)) != len(r) or set(r) != set(range(len(r))) for r in kq.tolist()])[0])
        raise ValueError(
            f"GATE refine_kq_table: got kq[{bad}] = {kq[bad].tolist()}; want a permutation of the "
            f"{kq.shape[1]} k points for every q; why: every k needs its partner k + q and k - q on the "
            "full grid; fix: build kq from the exact grid nodes (refine_stage.grid_kpoints)."
        )
    return kinv.astype(np.int32)

def _validate_vertices(vertices, n_s: int | None, caller: str) -> tuple[int, ...]:
    verts = tuple(int(v) for v in vertices)
    if not verts or any(v < 0 or v > 3 for v in verts):
        raise ValueError(f"{caller}: vertices must be nonempty with entries in 0..3; got {verts}")
    if n_s is not None and verts != (0,) and int(n_s) != 4:
        raise ValueError(f"{caller}: non-scalar vertices {verts} require 4-spinor wavefunctions (n_s=4); got n_s={n_s}")
    return verts

def _pack_crc_vertices(crc_3d, nr: int, inner_dim: int, verts: tuple[int, ...]):
    if verts == (0,):
        return crc_3d.reshape(nr, inner_dim)
    from .face_grid import _apply_vertex_right
    return jnp.concatenate([_apply_vertex_right(crc_3d, v, axis=1, conjugate=True).reshape(nr, inner_dim) for v in verts], axis=0)

def _apply_trs_spinor(arr, ns_i: int):
    if ns_i == 2:
        return jnp.stack([arr[:, 1, :], -arr[:, 0, :]], axis=1)
    if ns_i == 4:
        return jnp.stack([arr[:, 1, :], -arr[:, 0, :], arr[:, 3, :], -arr[:, 2, :]], axis=1)
    return arr

def _mesh_flat_rank(mesh, axes: tuple[str, ...]):
    rank = jnp.int32(0)
    for ax in axes:
        rank = rank * jnp.int32(int(mesh.shape[ax])) + lax.axis_index(ax)
    return rank

def _unpadded_c_spec(mesh, n_k: int, n_p: int) -> PartitionSpec:
    n_dev, axes = int(mesh.devices.size), tuple(mesh.axis_names)
    if n_dev > 1 and n_k % n_dev == 0:
        return PartitionSpec(None, None, axes)
    return PartitionSpec(None, axes) if (n_dev > 1 and n_p % n_dev == 0) else PartitionSpec()

# ── Cached allocation, slice, and io_callback loader JITs ────────────────────────────────────────────────────────────
@lru_cache(maxsize=64)
def _jit_zeros(mesh, spec: PartitionSpec, shape: tuple[int, ...], dtype_name: str):
    dt = getattr(jnp, dtype_name)
    def _alloc(): return jnp.zeros(shape, dt)
    return jax.jit(_alloc, out_shardings=NamedSharding(mesh, spec))

@lru_cache(maxsize=64)
def _jit_slice_axis0(mesh, spec: PartitionSpec, stop0: int):
    n0 = int(stop0)
    def _slice0(a): return a[:n0]
    return jax.jit(_slice0, out_shardings=NamedSharding(mesh, spec))

@lru_cache(maxsize=64)
def _jit_slice_axis1(mesh, spec: PartitionSpec, p0: int, p1: int):
    s0, s1 = int(p0), int(p1)
    def _slice1(x): return x[:, s0:s1]
    return jax.jit(_slice1, out_shardings=NamedSharding(mesh, spec))

@lru_cache(maxsize=64)
def _jit_slice_4d_k_b(mesh, spec: PartitionSpec, k_stop: int | None, b0: int | None, b1: int | None, kpad: int = 0):
    ks, s0, s1, kp = (None if k_stop is None else int(k_stop)), (None if b0 is None else int(b0)), (None if b1 is None else int(b1)), int(kpad)
    def _slice_pad(a):
        sub = a[:ks, s0:s1] if (s0 is not None or s1 is not None) else a[:ks]
        return sub if kp == 0 else jnp.pad(sub, ((0, kp), (0, 0), (0, 0), (0, 0)))
    return jax.jit(_slice_pad, out_shardings=NamedSharding(mesh, spec))

@lru_cache(maxsize=64)
def _jit_psi_loader(mesh, spec: PartitionSpec, shape_t: tuple[int, int, int]):
    """Cached ``shard_map`` pulling ``psi(G)`` per k-index via ``io_callback`` (1 compile per shape/mesh/spec)."""
    sds = jax.ShapeDtypeStruct(tuple(int(a) for a in shape_t), jnp.complex128)
    def _dispatch(slot_id, k): return _IO_FETCH_SLOTS[int(slot_id)](int(k))
    def _load(ks_loc, slot_id): return lax.map(lambda k: io_callback(_dispatch, sds, slot_id, k, ordered=False), ks_loc)
    return _jitted_smap(mesh, _load, (spec, PartitionSpec()), spec)

def _load_psi_slice(read_psi_G, idx_d, nk: int, shape_t: tuple[int, int, int], mesh, spec: PartitionSpec,
                    *, b0: int | None = None, b1: int | None = None):
    """Load ``psi(G)[b0:b1]`` for device indices ``idx_d`` using cached :func:`_jit_psi_loader`."""
    shape_t = tuple(int(a) for a in shape_t)
    zero_k = np.zeros(shape_t, dtype=np.complex128)
    has_slice = (b0 is not None or b1 is not None)
    # Only bypass local_cache when spec[0] spans ALL mesh axes so each ki is uniquely
    # owned per device (avoiding pinning O(nk * nb * ns * ng) host RAM); partial
    # sharding (e.g. P("x") on a 2D ("x", "y") mesh) replicates each ki along the
    # remaining axes and keeps local_cache enabled to deduplicate reads.
    mesh_axes = set(getattr(mesh, "axis_names", ())) if mesh is not None else set()
    if len(spec) > 0 and spec[0] is not None and mesh_axes:
        spec0 = spec[0]
        spec0_axes = (spec0,) if isinstance(spec0, str) else tuple(ax for ax in spec0 if ax is not None)
        k_sharded = set(spec0_axes) >= mesh_axes
    else:
        k_sharded = False
    local_cache: dict[int, np.ndarray] = {}
    in_flight: dict[int, threading.Event] = {}
    cache_lock = threading.Lock()

    def _slice_copy(raw) -> np.ndarray:
        if has_slice:
            # Copy the band slice before dropping raw so neither local_cache nor the
            # caller retains the full (n_band, n_s, n_g) array via a NumPy view.
            return np.array(raw[b0:b1], dtype=np.complex128, copy=True, order="C")
        return np.asarray(raw, dtype=np.complex128)

    def _fetch(ki: int) -> np.ndarray:
        if ki >= nk:
            return zero_k
        if k_sharded:
            raw = read_psi_G(ki)
            arr = _slice_copy(raw)
            del raw
            return arr
        while True:
            with cache_lock:
                arr = local_cache.get(ki)
                if arr is not None:
                    return arr
                ev = in_flight.get(ki)
                if ev is None:
                    ev = threading.Event()
                    in_flight[ki] = ev
                    owner = True
                else:
                    owner = False
            if not owner:
                ev.wait()
                continue
            try:
                # Perform I/O strictly outside cache_lock so distinct k-points overlap.
                raw = read_psi_G(ki)
                arr = _slice_copy(raw)
                del raw
                with cache_lock:
                    local_cache[ki] = arr
                return arr
            finally:
                with cache_lock:
                    in_flight.pop(ki, None)
                ev.set()

    from runtime.jax_support import jit_debug_callback_safe

    if not jit_debug_callback_safe():
        global_shape = (int(idx_d.shape[0]), *shape_t)
        try:
            local_pairs = []
            for sh in idx_d.addressable_shards:
                ks_loc = np.asarray(sh.data, dtype=np.int64).reshape(-1)
                if ks_loc.size == 0:
                    buf = np.empty((0, *shape_t), dtype=np.complex128)
                else:
                    buf = np.stack([_fetch(int(k)) for k in ks_loc], axis=0)
                local_pairs.append((sh.device, buf))
            out = put_local_device_shards(global_shape, NamedSharding(mesh, spec), local_pairs)
            jax.block_until_ready(out)
            return out
        finally:
            local_cache.clear()

    with _IO_SLOT_LOCK:
        slot_id = next(i for i in range(len(_IO_FETCH_SLOTS) + 1) if i not in _IO_FETCH_SLOTS)
        _IO_FETCH_SLOTS[slot_id] = _fetch
    slot_d = device_put_process_local_cached(np.int32(slot_id), NamedSharding(mesh, PartitionSpec()))
    try:
        out = _jit_psi_loader(mesh, spec, shape_t)(idx_d, slot_d)
        jax.block_until_ready(out)
        return out
    finally:
        with _IO_SLOT_LOCK:
            _IO_FETCH_SLOTS.pop(slot_id, None)
        local_cache.clear()

def _load_psi_indices(read_psi_G, idx_np: np.ndarray, nk: int, shape, mesh, spec: PartitionSpec):
    idx_d = device_put_process_local(np.asarray(idx_np, dtype=np.int32), NamedSharding(mesh, spec))
    try:
        return _load_psi_slice(read_psi_G, idx_d, nk, tuple(int(a) for a in shape), mesh, spec)
    finally:
        _safe_delete(idx_d)

def load_psi_resident(read_psi_G, n_k: int, shape, mesh):
    """Pull ``psi(G)`` of every k onto every device of ``mesh`` once via ``io_callback(read_psi_G)``."""
    return _load_psi_indices(read_psi_G, np.arange(n_k, dtype=np.int32), n_k, shape, mesh, PartitionSpec())

# ── Resident psi & cache lifecycle ───────────────────────────────────────────────────────────────────────────────────
def _psi_shape_cached(problem: RefineProblem) -> tuple[int, int, int]:
    fn = problem.read_psi_G
    hit = _PSI_SHAPE_CACHE.get("slot")
    if hit is not None and _same_obj(hit[0], fn):
        return hit[1]
    preset = getattr(fn, "psi_shape", None)
    if preset is not None:
        shape = tuple(int(a) for a in preset)
    else:
        shape = next((e[3] for c in (_RESIDENT, _RESIDENT_K) for e in c.values() if _same_obj(e[0], fn)), None)
        if shape is None:
            shape = tuple(int(a) for a in np.shape(fn(0)))
    _PSI_SHAPE_CACHE.clear()
    _PSI_SHAPE_CACHE["slot"] = (_make_ref(fn), shape)
    return shape

def _cached_psi(cache: dict, key, fn):
    hit = cache.get(key)
    return hit[1][0] if (hit is not None and _same_obj(hit[0], fn)) else None

def _store_resident(cache: dict, key, problem: RefineProblem, psi, sharding, shape, kpad: int = 0):
    live_np = np.asarray(problem.live, dtype=bool)
    miller_safe = np.where(live_np[..., None], np.asarray(problem.miller, dtype=np.int32), np.int32(0))
    tables = tuple(
        device_put_process_local(np.ascontiguousarray(_pad0_np(np.asarray(a, dt), kpad)), sharding)
        for a, dt in ((miller_safe, np.int32), (live_np, bool), (problem.kpts, np.float64))
    )
    pack, g_bounds = (psi,) + tables, _g_bounds_from_miller(miller_safe, live_np)
    cache[key] = (_make_ref(problem.read_psi_G), pack, g_bounds, shape)
    return pack, g_bounds, shape

def _resident(problem: RefineProblem, mesh):
    hit = _RESIDENT.get(mesh)
    if hit is not None and _same_obj(hit[0], problem.read_psi_G):
        return hit[1], hit[2], hit[3]
    _RESIDENT.clear()
    nk, shape, n_dev = len(problem.live), _psi_shape_cached(problem), int(mesh.devices.size)
    psi_k = _cached_psi(_RESIDENT_K, (mesh, -(-nk // n_dev) * n_dev), problem.read_psi_G)
    if psi_k is not None:
        psi = _jit_slice_axis0(mesh, PartitionSpec(), nk)(psi_k)
        _RESIDENT_K.clear()
    else:
        psi = load_psi_resident(problem.read_psi_G, nk, shape, mesh)
    return _store_resident(_RESIDENT, mesh, problem, psi, NamedSharding(mesh, PartitionSpec()), shape)

def _resident_k_sharded(problem: RefineProblem, mesh, nk_pad: int):
    key = (mesh, int(nk_pad))
    hit = _RESIDENT_K.get(key)
    if hit is not None and _same_obj(hit[0], problem.read_psi_G):
        return hit[1], hit[2], hit[3]
    _RESIDENT_K.clear()
    by_k_spec, nk, shape = PartitionSpec(tuple(mesh.axis_names)), len(problem.live), _psi_shape_cached(problem)
    by_k, kpad, psi_rep = NamedSharding(mesh, by_k_spec), int(nk_pad) - nk, _cached_psi(_RESIDENT, mesh, problem.read_psi_G)
    if psi_rep is not None:
        psi_pad = _jit_slice_4d_k_b(mesh, by_k_spec, None, None, None, kpad=kpad)(psi_rep) if kpad > 0 else device_put_process_local(psi_rep, by_k)
    else:
        psi_pad = _load_psi_indices(problem.read_psi_G, np.arange(nk_pad, dtype=np.int32), nk, shape, mesh, by_k_spec)
    return _store_resident(_RESIDENT_K, key, problem, psi_pad, by_k, shape, kpad=kpad)

def release_probe_caches() -> None:
    """Release all module-level probe projection GPU caches and compiled kernels."""
    _delete_cache_arrays((_PROBE_C_CACHE, _PROBE_TBL_CACHE), keep=(_RESIDENT, _RESIDENT_K))
    for cache in (_KERNEL, _PROBE_C_CACHE, _PROBE_TBL_CACHE, _SLICE_Q_CACHE, _SHARDED_PROBE_CACHE):
        cache.clear()
    for fn in (_jit_zeros, _jit_slice_axis0, _jit_slice_axis1, _jit_slice_4d_k_b, _jit_psi_loader):
        fn.cache_clear()

def release_refine_caches() -> None:
    """Release all module-level GPU/host refinement caches (resident psi, probes, and descent)."""
    _delete_cache_arrays((_RESIDENT, _RESIDENT_K, _PROBE_C_CACHE, _PROBE_TBL_CACHE))
    for cache in (_RESIDENT, _RESIDENT_K, _PSI_SHAPE_CACHE):
        cache.clear()
    release_probe_caches()
    rd = sys.modules.get(f"{__package__ or 'centroid'}.refine_descent")
    if rd is not None and hasattr(rd, "release_descent_caches"):
        rd.release_descent_caches()

def clear_refine_probes_caches() -> None:
    """Canonical clear hook matching :func:`centroid.refine_face.clear_refine_face_caches`."""
    release_refine_caches()

# ── Probe draw, block sizing, and compact-box geometry ───────────────────────────────────────────────────────────────
def _blocks(nl: int, nq: int, ns: int, m_r: int, n_p: int, *, block_bytes: float | None = None, batch_bytes: float | None = None):
    """``(lb, nlb, pb, nbt)``: left bands per block/blocks and probes per batch/batches."""
    lb, nlb = _ceil_split(nl, (_BLOCK_BYTES if block_bytes is None else block_bytes) // (2 * nq * ns * m_r * 16))
    pb, nbt = _ceil_split(n_p, (_BATCH_BYTES if batch_bytes is None else batch_bytes) // (lb * ns * m_r * 16))
    return lb, nlb, pb, nbt

def draw_probes(sqrt_v, *, n_random: int, n_det: int, seed: int) -> np.ndarray:
    """Probe amplitudes ``xi (n_q, n_det + n_random, n_g) complex128`` (deterministic probes first)."""
    sqrt_v = np.asarray(sqrt_v, dtype=np.float64)
    n_q, n_g = sqrt_v.shape
    top, rng = np.argsort(-sqrt_v, axis=1, kind="stable")[:, :n_det], np.random.default_rng(int(seed) + _STREAM)
    xi = np.zeros((n_q, n_det + n_random, n_g), dtype=np.complex128)
    if n_random:
        xi[:, n_det:] = np.exp(2j * np.pi * rng.random((n_q, n_random, n_g))) / np.sqrt(n_random)
    for j in range(n_q):
        xi[j][:, top[j]] = 0.0
        xi[j, np.arange(n_det), top[j]] = 1.0
    return xi * sqrt_v[:, None, :]

def _axis_supports(g_int: np.ndarray, mask: np.ndarray | None, grid) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n, pts, z = np.asarray(grid, dtype=np.int64), np.asarray(g_int, dtype=np.int64), np.zeros(1, dtype=np.int64)
    pts = pts[np.asarray(mask, dtype=bool)] if mask is not None else pts.reshape(-1, 3)
    return tuple(np.unique(np.concatenate([np.mod(pts[:, a], n[a]) if pts.size else z, z])).astype(np.int32) for a in range(3))

def _flat_compact(g_int: np.ndarray, grid, sups, mask: np.ndarray | None = None, *, dead_value: int = 0) -> np.ndarray:
    n, g, (s0, s1, s2) = np.asarray(grid, dtype=np.int64), np.asarray(g_int, dtype=np.int64), sups
    flat = ((np.searchsorted(s0, np.mod(g[..., 0], n[0])) * len(s1) + np.searchsorted(s1, np.mod(g[..., 1], n[1]))) * len(s2)
            + np.searchsorted(s2, np.mod(g[..., 2], n[2]))).astype(np.int32)
    return np.where(np.asarray(mask, dtype=bool), flat, np.int32(dead_value)) if mask is not None else flat

def _probe_sphere_plans(grid, w_sups, l_sups, r_sups, mesh):
    sw, sl, sr = (SphereBoxPlan.from_supports(grid, *s) for s in (w_sups, l_sups, r_sups))
    return sw, sl, sw.plan_to_rbox(norm="backward", mesh=mesh), sl.plan_to_rbox(norm="backward", mesh=mesh), sr.plan_to_gsphere(norm="backward", mesh=mesh)

def _umklapp(kpts, qpts, kq):
    kinv = k_minus_q(kq)
    d = np.asarray(kpts, np.float64)[kinv] + np.asarray(qpts, np.float64)[:, None, :] - np.asarray(kpts, np.float64)[None, :, :]
    g0 = np.rint(d)
    if np.abs(d - g0).max() > 1e-9:
        raise ValueError(
            f"GATE refine_kq_table: got k + q - k[kq] off the integers by {np.abs(d - g0).max():.1e}; "
            "want a reciprocal lattice vector for every (q, k); why: the umklapp of the projection is an "
            "integer shift of the sphere; fix: pass the exact grid nodes as kpts and qpts."
        )
    return kinv.astype(np.int32), g0.astype(np.int64)

def _alias_free_box(miller, live, probe_miller, kinv, g0, fft_grid):
    miller, big = np.asarray(miller, np.int64), np.iinfo(np.int64).max
    lo, hi = np.where(live[..., None], miller, big).min(axis=1), np.where(live[..., None], miller, -big).max(axis=1)
    p_lo, p_hi = np.min(probe_miller, axis=0), np.max(probe_miller, axis=0)
    need = np.maximum(p_hi - p_lo + 1, (hi - lo + 1).max(axis=0))
    for j in range(len(kinv)):
        lo_l, hi_l = lo[kinv[j]], hi[kinv[j]]
        need = np.maximum(need, np.maximum((p_hi[None] + hi_l - lo + g0[j]).max(axis=0), (hi - g0[j] - lo_l - p_lo[None]).max(axis=0)) + 1)
    return tuple(int(min(int(n), _smooth_box(int(x)))) for n, x in zip(fft_grid, need))

def _probe_box_tables(miller, live, kpts, kq, qpts, probe_miller, fft_grid):
    """Shared host geometry builder for both :func:`project_probes` and :func:`project_probes_sharded`."""
    miller_a, live_a, pm = np.asarray(miller), np.asarray(live, bool), np.asarray(probe_miller, np.int64)
    n_k, n_g_sph = live_a.shape
    kinv, g0 = _umklapp(kpts, qpts, kq)
    grid = _alias_free_box(miller_a, live_a, pm, kinv, g0, fft_grid)
    ar_g, ar_mask = miller_a[None] - g0[:, :, None, :], np.broadcast_to(live_a[None], (len(qpts), n_k, n_g_sph))
    w_sups, l_sups, r_sups = _axis_supports(pm, None, grid), _axis_supports(miller_a, live_a, grid), _axis_supports(ar_g, ar_mask, grid)
    ml_box = int(len(l_sups[0]) * len(l_sups[1]) * len(l_sups[2]))
    return (grid, kinv, (w_sups, l_sups, r_sups), _flat_compact(pm, grid, w_sups),
            _flat_compact(miller_a, grid, l_sups, mask=live_a, dead_value=ml_box),
            _flat_compact(ar_g, grid, r_sups, mask=ar_mask))

# ── 1-slot cached device psi & probe tables ──────────────────────────────────────────────────────────────────────────
def _get_probe_c_dev(problem, mesh, kps_d, nk: int, nk_pad: int, left, right, n_band: int, n_s: int, n_g_sph: int,
                     budget: int, dev_cr: bool, hoist_ul: bool, dev_cl: bool):
    """1-slot cached device ``(cr_arg, cl_arg)`` reusing ``_RESIDENT``/``_RESIDENT_K``."""
    read_psi_G, axes, n_dev = problem.read_psi_G, tuple(mesh.axis_names), int(mesh.devices.size)
    (l0, l1), (r0, r1) = left, right
    key = (mesh, int(nk), int(nk_pad), left, right, bool(dev_cr), bool(hoist_ul), bool(dev_cl))
    hit = _PROBE_C_CACHE.get(key)
    if hit is not None and _same_obj(hit[0], read_psi_G):
        return hit[1]
    if _PROBE_C_CACHE:
        _delete_cache_arrays((_PROBE_C_CACHE,), keep=(_RESIDENT, _RESIDENT_K))
        _PROBE_C_CACHE.clear()

    sh_spec, rep_spec, dummy = PartitionSpec(axes), PartitionSpec(), None
    rep = NamedSharding(mesh, rep_spec)
    def _dummy():
        nonlocal dummy
        if dummy is None:
            dummy = device_put_process_local(np.zeros((1,), dtype=np.complex128), rep)
        return dummy

    psi_rep = _cached_psi(_RESIDENT, mesh, read_psi_G)
    psi_k = _cached_psi(_RESIDENT_K, (mesh, int(nk_pad)), read_psi_G) if (psi_rep is None and n_dev > 1) else None
    if dev_cr and psi_rep is None and psi_k is None and ((nk_pad // n_dev) * n_band * n_s * n_g_sph * 16) <= int(_CR_DEV_HBM_FRACTION * budget):
        if n_dev > 1:
            psi_k = _resident_k_sharded(problem, mesh, nk_pad)[0][0]
        else:
            psi_rep = _resident(problem, mesh)[0][0]
    kpad = nk_pad - nk

    def _load_or_slice(b0: int, b1: int, sharded: bool):
        if sharded:
            if psi_k is not None:
                return psi_k if (b0 == 0 and b1 == n_band) else _jit_slice_4d_k_b(mesh, sh_spec, None, b0, b1)(psi_k)
            if psi_rep is not None:
                return psi_rep if (kpad == 0 and n_dev == 1 and b0 == 0 and b1 == n_band) else _jit_slice_4d_k_b(mesh, sh_spec, None, b0, b1, kpad=kpad)(psi_rep)
            return _load_psi_slice(read_psi_G, kps_d, nk, (b1 - b0, n_s, n_g_sph), mesh, sh_spec, b0=b0, b1=b1)
        if psi_rep is not None:
            return psi_rep if (b0 == 0 and b1 == n_band) else _jit_slice_4d_k_b(mesh, rep_spec, None, b0, b1)(psi_rep)
        if psi_k is not None:
            return _jit_slice_4d_k_b(mesh, rep_spec, nk, b0, b1)(psi_k)
        ks_l = device_put_process_local(np.arange(nk, dtype=np.int32), rep)
        try:
            return _load_psi_slice(read_psi_G, ks_l, nk, (b1 - b0, n_s, n_g_sph), mesh, rep_spec, b0=b0, b1=b1)
        finally:
            _safe_delete(ks_l)

    cr_arg = _load_or_slice(r0, r1, True) if dev_cr else _dummy()
    if hoist_ul and n_dev > 1:
        cl_arg = ((cr_arg if (l0 == r0 and l1 == r1) else _jit_slice_4d_k_b(mesh, sh_spec, None, l0 - r0, l1 - r0)(cr_arg))
                  if (dev_cr and r0 <= l0 and l1 <= r1) else _load_or_slice(l0, l1, True))
    else:
        cl_arg = _load_or_slice(l0, l1, False) if dev_cl else _dummy()

    _PROBE_C_CACHE[key] = (_make_ref(read_psi_G), (cr_arg, cl_arg))
    return cr_arg, cl_arg

def _get_probe_tables_dev(problem, qpts, probe_miller, fft_grid, mesh, nk: int, nk_pad: int, nq: int, nq_pad: int,
                          left, right, n_s: int, n_g_sph: int, budget: int, *, n_v: int = 1):
    """1-slot cached alias-free box, compact Fourier supports, and kp index tables."""
    refs = (problem.miller, problem.live, problem.kpts, problem.kq, qpts, probe_miller)
    axes, n_dev = tuple(mesh.axis_names), int(mesh.devices.size)
    key = (tuple(int(x) for x in fft_grid), mesh, int(nk), int(nk_pad), int(nq), int(nq_pad), left, right, int(n_v))
    hit = _PROBE_TBL_CACHE.get(key)
    if hit is not None and all(a is b for a, b in zip(hit[0], refs)):
        return hit[1]
    if _PROBE_TBL_CACHE:
        _delete_cache_arrays((_PROBE_TBL_CACHE,), keep=(_RESIDENT, _RESIDENT_K, _PROBE_C_CACHE))
        _PROBE_TBL_CACHE.clear()

    grid, kinv, supports, i_s, a_l, a_r_q = _probe_box_tables(problem.miller, problem.live, problem.kpts, problem.kq, qpts, probe_miller, fft_grid)
    m_r, nl, nb = int(np.prod(grid)), left[1] - left[0], right[1] - right[0]
    dev_cr = ((nk_pad // n_dev) * nb * n_s * n_g_sph * 16) <= int(_CR_DEV_HBM_FRACTION * budget)
    dev_cl = (nk * nl * n_s * n_g_sph * 16) <= int(_CL_DEV_HBM_FRACTION * budget)
    hoist_ul = dev_cl and ((nk * nl * n_s * m_r * 16) <= int(_UL_HOIST_HBM_FRACTION * budget))

    kps, nq_tot = np.arange(nk_pad, dtype=np.int32), int(n_v) * int(nq)
    kps_safe = np.minimum(kps, nk - 1)
    kq_pad = np.tile(np.asarray(problem.kq, np.int32), (int(n_v), 1))[np.concatenate([np.arange(nq_tot, dtype=np.int32), np.zeros(nq_pad - nq_tot, dtype=np.int32)])]
    sh, rep = NamedSharding(mesh, PartitionSpec(axes)), NamedSharding(mesh, PartitionSpec())
    put_sh = lambda a: device_put_process_local(np.ascontiguousarray(a), sh)
    put_rep = lambda a: device_put_process_local(np.ascontiguousarray(a), rep)
    il_rep = put_rep(a_l)
    entry = (grid, dev_cr, dev_cl, hoist_ul, supports, put_sh(kps), put_sh(kinv.T[kps_safe]),
             put_sh(np.transpose(a_r_q, (1, 0, 2))[kps_safe]), put_sh(kq_pad), put_rep(i_s),
             put_sh(a_l[kps_safe]) if (dev_cl and n_dev > 1) else il_rep, il_rep)
    _PROBE_TBL_CACHE[key] = (refs, entry)
    return entry

# ── Sharded mesh program (project_probes) ────────────────────────────────────────────────────────────────────────────
def _kernel(read_psi_G, mesh, grid, shapes, left, right, nq: int, nq_pad: int, nbt: int, pb: int, n_p: int,
            lb: int, nlb: int, hoist_w: bool, hoist_ul: bool, dev_cr: bool, dev_cl: bool,
            hoist_ul_blk: bool = False, supports=None, vertices: tuple[int, ...] = (0,)):
    """Jitted ``shard_map`` computing ``c_pad (nq_pad, n_p, nk, L, B)`` sharded ``by_q`` via ``lax.all_to_all``."""
    import lxkit
    verts = tuple(int(v) for v in vertices)
    n_v, nq_tot, (n_k, _, ns, ng) = len(verts), len(verts) * int(nq), shapes
    (l0, l1), (r0, r1) = left, right
    nl, nb, nl_pad = l1 - l0, r1 - r0, lb * nlb
    nb_v, axes, n_dev, m_r = n_v * nb, tuple(mesh.axis_names), int(mesh.devices.size), int(np.prod(grid))
    w_sups, l_sups, r_sups = (tuple(np.arange(d, dtype=np.int32) for d in grid),) * 3 if supports is None else supports
    sup_key = tuple(tuple(a.tobytes() for a in s) for s in (w_sups, l_sups, r_sups))
    key = (mesh, tuple(grid), tuple(shapes), tuple(left), tuple(right), int(nq), int(nq_pad), int(nbt), int(pb),
           int(n_p), int(lb), int(nlb), bool(hoist_w), bool(hoist_ul), bool(dev_cr), bool(dev_cl), bool(hoist_ul_blk), sup_key, verts)
    hit = _KERNEL.get(key)
    if hit is not None and (hit[0] is None or _same_obj(hit[0], read_psi_G)):
        return hit[1]
    _KERNEL.clear()

    mr_out = int(np.prod([len(a) for a in r_sups]))
    splan_w, splan_l, plan_w, plan_ul, plan_r = _probe_sphere_plans(grid, w_sups, l_sups, r_sups, mesh)
    need_io_r, need_io_l = not dev_cr, (not hoist_ul) and (not hoist_ul_blk) and (not dev_cl)
    if need_io_r or need_io_l:
        from runtime.jax_support import has_local_cpu_device
        if not has_local_cpu_device():
            raise RuntimeError(
                "GATE refine_probes_io_callback: streamed probe projection requires "
                "jax.experimental.io_callback, which needs a local CPU device; "
                "include 'cpu' in JAX_PLATFORMS (e.g. JAX_PLATFORMS=rocm,cpu)."
            )
    sds_r = jax.ShapeDtypeStruct((nb, ns, ng), jnp.complex128) if need_io_r else None
    sds_l1 = jax.ShapeDtypeStruct((nl, ns, ng), jnp.complex128) if need_io_l else None
    zero_r = np.zeros((nb, ns, ng), dtype=np.complex128) if need_io_r else None
    fetch_r = (lambda kp: zero_r if int(kp) >= n_k else np.asarray(read_psi_G(int(kp))[r0:r1], np.complex128)) if need_io_r else None
    fetch_l1 = (lambda k: np.asarray(read_psi_G(int(k))[l0:l1], np.complex128)) if need_io_l else None

    def _run_body(kps, kinv, i_r, kq_loc, xi, i_s, i_l, cr_arg, cl_arg):
        _w_batch = lambda xi_b: plan_w(splan_w.scatter_to_compact(xi_b, i_s, compact_index=True))
        _u_one = lambda c, il: plan_ul(splan_l.scatter_to_compact(c, il, compact_index=True))
        probe_all = (lax.map(_w_batch, xi[:, 0]) if nbt == 1 else lax.map(lambda xq: lax.map(_w_batch, xq), xi)) if hoist_w else xi

        def _eval_u(u_blk, n_blk: int, ir_j, q_probe, crc):
            def one_batch(p_b):
                w = p_b if hoist_w else _w_batch(p_b)
                t_g = jnp.take(plan_r(w[:, None, None] * u_blk[None]).reshape(pb * n_blk, ns, mr_out), ir_j, axis=-1, mode="clip").reshape(pb * n_blk, ns * ng)
                return (m_r * lax.dot_general(t_g, crc, (((1,), (1,)), ((), ())))).reshape(pb, n_blk, nb_v)
            return one_batch(q_probe if hoist_w else q_probe[0])[None] if nbt == 1 else lax.map(one_batch, q_probe)

        def _make_u_all(c_in):
            # Keep padded nk_pad carrier directly (k_l < n_k <= nk_pad): eliminates Rule 5.2A trailing slice copy.
            return lax.all_gather(lax.map(lambda ka: _u_one(ka[0], ka[1]), (c_in, i_l)), axes, axis=0, tiled=True) if n_dev > 1 else lax.map(lambda ka: _u_one(ka[0], ka[1]), (c_in[:n_k], i_l[:n_k]))

        def _fetch_cr(a):
            _, ks, ir, cr = a if dev_cr else (*a, io_callback(fetch_r, sds_r, a[0], ordered=False))
            return ks, ir, _pack_crc_vertices(jnp.conj(cr), nb, ns * ng, verts)

        kp_in = (kps, kinv, i_r, cr_arg) if dev_cr else (kps, kinv, i_r)
        if hoist_ul_blk:
            cl_pad = jnp.pad(cl_arg, ((0, 0), (0, nl_pad - nl), (0, 0), (0, 0))) if nl_pad > nl else cl_arg
            def one_blk(b):
                u_b = _make_u_all(lax.dynamic_slice_in_dim(cl_pad, b * lb, lb, axis=1))
                out_b = lax.map(lambda a: (lambda ks, ir, crc: lax.map(lambda qa: _eval_u(u_b[qa[0]], lb, qa[1], qa[2], crc), (ks, ir, probe_all)))(*_fetch_cr(a)), kp_in)
                return out_b.reshape(out_b.shape[0], nq, nbt * pb, lb, nb_v)[:, :, :n_p]
            out_blks = lax.map(one_blk, jnp.arange(nlb, dtype=jnp.int32))
            out_loc = jnp.moveaxis(out_blks, 0, 3).reshape(out_blks.shape[1], nq, n_p, nl_pad, nb_v)[:, :, :, :nl]
        else:
            u_l_all = _make_u_all(cl_arg) if hoist_ul else None
            def one_kp(a):
                ks, ir, crc = _fetch_cr(a)
                def one_q(q_args):
                    k_l, ir_j, q_probe = q_args
                    if hoist_ul:
                        return _eval_u(u_l_all[k_l], nl, ir_j, q_probe, crc)
                    cl, il_k = (cl_arg[k_l] if dev_cl else io_callback(fetch_l1, sds_l1, k_l, ordered=False)), i_l[k_l]
                    if nlb == 1:
                        return _eval_u(_u_one(cl, il_k), nl, ir_j, q_probe, crc)
                    if nl_pad > nl:
                        cl = jnp.pad(cl, ((0, nl_pad - nl), (0, 0), (0, 0)))
                    o = lax.map(lambda cb: _eval_u(_u_one(cb, il_k), lb, ir_j, q_probe, crc), cl.reshape(nlb, lb, ns, ng))
                    return jnp.moveaxis(o, 0, 2).reshape(nbt, pb, nl_pad, nb_v)[:, :, :nl]
                return lax.map(one_q, (ks, ir, probe_all))
            out_loc = lax.map(one_kp, kp_in)
            out_loc = out_loc.reshape(out_loc.shape[0], nq, nbt * pb, nl, nb_v)[:, :, :n_p]

        if verts != (0,):
            out_loc = out_loc.reshape(out_loc.shape[0], nq, n_p, nl, n_v, nb).transpose(0, 4, 1, 2, 3, 5).reshape(out_loc.shape[0], nq_tot, n_p, nl, nb)
        if n_dev > 1 and nq_tot < n_dev:
            # P > nq_tot (so nq_loc == 1, nq_pad == n_dev): gather one q at a time
            # with O(nq_tot) memory/traffic instead of padding axis 1 to O(P) zeros.
            rank = _mesh_flat_rank(mesh, axes)
            init = jnp.zeros((out_loc.shape[0] * n_dev, n_p, nl, nb), dtype=out_loc.dtype)

            def _gather_q(q_i, buf):
                q_sl = lax.dynamic_index_in_dim(out_loc, q_i, axis=1, keepdims=False)
                full_k = lax.all_gather(q_sl, axes, axis=0, tiled=True)
                return jnp.where(rank == q_i, full_k, buf)

            my_q = lax.fori_loop(0, nq_tot, _gather_q, init)
            return jnp.transpose(my_q[kq_loc[0]], (1, 0, 2, 3))[None]
        if nq_pad > nq_tot:
            out_loc = jnp.pad(out_loc, ((0, 0), (0, nq_pad - nq_tot), (0, 0), (0, 0), (0, 0)))
        by_q_loc = lxkit.all_to_all(out_loc, axes, split_axis=1, concat_axis=0, tiled=True) if n_dev > 1 else out_loc
        return jax.vmap(lambda q_i, kq_q: jnp.transpose(by_q_loc[kq_q, q_i], (1, 0, 2, 3)))(jnp.arange(kq_loc.shape[0], dtype=jnp.int32), kq_loc)

    sh, rep = PartitionSpec(axes), PartitionSpec()
    shard_cl = (hoist_ul or hoist_ul_blk) and n_dev > 1
    f = _jitted_smap(mesh, _run_body, (sh, sh, sh, sh, rep, rep, sh if shard_cl else rep, sh if dev_cr else rep, sh if shard_cl else rep), sh)
    _KERNEL[key] = (_make_ref(read_psi_G) if (need_io_r or need_io_l) else None, f)
    return f

# ── Sharded probe projection kernels & helpers ───────────────────────────────────────────────────────────────────────
def _trs_g_gather_map(miller_src: np.ndarray, live_src: np.ndarray, k_src: np.ndarray,
                      miller_dst: np.ndarray, live_dst: np.ndarray, k_dst: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    lv0, lvc = np.asarray(live_src, dtype=bool), np.asarray(live_dst, dtype=bool)
    ng, g0, gc = int(lvc.shape[0]), np.asarray(miller_src, dtype=np.int64)[lv0], np.asarray(miller_dst, dtype=np.int64)[lvc]
    gp = -g0 - np.rint(np.asarray(k_src, dtype=np.float64) + np.asarray(k_dst, dtype=np.float64)).astype(np.int64)[None, :]
    if len(g0) > 0 and len(gc) > 0 and max(int(np.max(np.abs(gc))), int(np.max(np.abs(gp)))) < int(_G_PACK_OFF):
        c_keys = _pack_g_int64(gc)
        c_ord = np.argsort(c_keys)
        c_sorted, gp_keys = c_keys[c_ord], _pack_g_int64(gp)
        pos = np.searchsorted(c_sorted, gp_keys, side="right") - 1
        in_b = pos >= 0
        dst = np.where(in_b & (c_sorted[np.where(in_b, pos, 0)] == gp_keys), c_ord[np.where(in_b, pos, 0)], -1)
    else:
        gmap = {(int(r[0]), int(r[1]), int(r[2])): j for j, r in enumerate(gc)}
        dst = np.array([gmap.get((int(r[0]), int(r[1]), int(r[2])), -1) for r in gp], dtype=np.int64)
    src_idx, valid_dst, valid = np.zeros(ng, dtype=np.int32), np.zeros(ng, dtype=bool), dst >= 0
    dst_pos = np.flatnonzero(lvc)[dst[valid]]
    src_idx[dst_pos], valid_dst[dst_pos] = np.flatnonzero(lv0)[valid].astype(np.int32), True
    return src_idx, valid_dst, bool((int(valid_dst.sum()) == int(lv0.sum())) and (int(lv0.sum()) == int(lvc.sum())))

def _plan_sharded_probe_batches(nl: int, nr: int, n_p: int, n_s: int, m_r: int, ng_pad: int, ng_p: int,
                                n_dev: int, budget: float, n_v: int = 1) -> tuple[int, int, int, int]:
    """Return ``(lb_loc, pb, nbt, xi_stage_p)`` sized from live device ``budget``."""
    bud = max(1.0, float(budget))
    grid_b, fft_b, tg_b, c_b = int(0.08 * bud), int(0.12 * bud), min(2 << 30, int(0.06 * bud)), min(1 << 30, int(0.03 * bud))
    nr_eff, ns_i, mr_i, ngp_i, nd_i = int(nr) * max(1, int(n_v)), int(n_s), int(m_r), int(ng_pad), max(1, int(n_dev))
    target_pb = min(int(n_p), 8)
    while target_pb > 4 and int(fft_b // max(1, target_pb * ns_i * mr_i * 16)) < 4:
        target_pb = max(4, target_pb // 2)
    lb_loc = max(1, min(-(-int(nl) // nd_i), max(1, int(grid_b // max(1, ns_i * mr_i * 16))),
                        max(1, int(tg_b // max(1, ns_i * ngp_i * 16))), max(1, int(c_b // max(1, nd_i * nr_eff * 16))),
                        max(1, int(fft_b // max(1, target_pb * ns_i * mr_i * 16)))))
    pb_cap = max(1, min(int(n_p), max(1, int(tg_b // max(1, lb_loc * ns_i * ngp_i * 16))),
                        max(1, int(fft_b // max(1, lb_loc * ns_i * mr_i * 16))),
                        max(1, int(c_b // max(1, lb_loc * nd_i * nr_eff * 16)))))
    pb, nbt = _ceil_split(n_p, pb_cap)
    return lb_loc, pb, nbt, max(1, min(pb, int((256 << 20) // max(1, int(ng_p) * 16))))

def _sharded_probe_kernels(mesh, grid, supports, ns: int, ng: int, ng_pad: int, lb_loc: int, pb: int, nbt: int,
                           n_p: int, nr: int, xi_stage_p: int | None = None, vertices: tuple[int, ...] = (0,)):
    """Compiled constant-shape lockstep ``shard_map`` kernels for G-sharded :func:`project_probes_sharded`."""
    import lxkit
    verts, xi_p = tuple(int(v) for v in vertices), int(pb) if xi_stage_p is None else int(xi_stage_p)
    w_sups, l_sups, r_sups = supports
    sup_key = tuple(tuple(a.tobytes() for a in s) for s in (w_sups, l_sups, r_sups))
    key = ("sharded_probe_g", mesh, tuple(int(x) for x in grid), sup_key, int(ns), int(ng), int(ng_pad),
           int(lb_loc), int(pb), int(nbt), int(n_p), int(nr), xi_p, verts)

    def _build():
        axes, n_dev, n_v = tuple(mesh.axis_names), int(mesh.devices.size), len(verts)
        ng_loc, lb_tot, m_r, mr_out = int(ng_pad) // n_dev, int(lb_loc) * n_dev, int(np.prod(grid)), int(np.prod([len(a) for a in r_sups]))
        nr_tot = n_v * int(nr)
        nr_step = max(1, min(nr_tot, int(_SHARDED_CPART_BYTES // max(1, int(pb) * lb_tot * 16))))
        n_rblk = -(-nr_tot // nr_step)
        nr_pad = n_rblk * nr_step
        splan_w, splan_l, plan_w, plan_ul, plan_r = _probe_sphere_plans(grid, w_sups, l_sups, r_sups, mesh)
        sh_sp, g_sp, rep_sp = PartitionSpec(axes), PartitionSpec(None, None, axes), PartitionSpec()
        proj_out_sp = PartitionSpec(None, axes, None) if verts == (0,) else PartitionSpec(None, None, axes, None)
        def _make_w(xb, i_s): return plan_w(splan_w.scatter_to_compact(xb, i_s, compact_index=True))
        def _make_ul(cl_loc, il_k): return plan_ul(splan_l.scatter_to_compact(cl_loc, il_k, compact_index=True))
        def _proj_q(u_l, w_q, ir_j, crc_loc):
            crc_mat = _pack_crc_vertices(crc_loc, nr, ns * ng_loc, verts)
            crc_tiles = (
                (jnp.pad(crc_mat, ((0, nr_pad - nr_tot), (0, 0))) if nr_pad > nr_tot else crc_mat)
                .reshape(n_rblk, nr_step, ns * ng_loc)
                if n_rblk > 1 else None
            )
            def one_b(w_b):
                t_g = jnp.take(plan_r(w_b[:, None, None] * u_l[None]).reshape(pb * lb_loc, ns, mr_out), ir_j, axis=2, mode="clip").reshape(pb, lb_loc, ns, ng)
                if ng_pad > ng:
                    t_g = jnp.pad(t_g, ((0, 0), (0, 0), (0, 0), (0, ng_pad - ng)))
                t_g_sh = lxkit.all_to_all(t_g, axes, split_axis=3, concat_axis=1, tiled=True) if n_dev > 1 else t_g
                t_flat = t_g_sh.reshape(pb * lb_tot, ns * ng_loc)
                if n_rblk == 1:
                    c_part = m_r * lax.dot_general(t_flat, crc_mat, (((1,), (1,)), ((), ()))).reshape(pb, lb_tot, nr_tot)
                    return ordered_psum_scatter(c_part, axes, scatter_dimension=1, tiled=True) if n_dev > 1 else c_part
                def _one_r(crc_r):
                    cp_r = m_r * lax.dot_general(t_flat, crc_r, (((1,), (1,)), ((), ()))).reshape(pb, lb_tot, nr_step)
                    return ordered_psum_scatter(cp_r, axes, scatter_dimension=1, tiled=True) if n_dev > 1 else cp_r
                # (n_rblk, pb, lb_loc, nr_step) -> (pb, lb_loc, nr_tot), sharded P(None, axes, None)
                c_blks = lax.map(_one_r, crc_tiles)
                return jnp.moveaxis(c_blks, 0, 2).reshape(pb, lb_loc, nr_pad)[:, :, :nr_tot]
            out = (lax.map(one_b, w_q) if nbt > 1 else one_b(w_q[0])[None]).reshape(nbt * pb, lb_loc, nr_tot)[:n_p]
            return out if verts == (0,) else out.reshape(n_p, lb_loc, n_v, nr).transpose(2, 0, 1, 3)
        return (_jitted_smap(mesh, _make_w, (rep_sp, rep_sp), rep_sp),
                _jitted_smap(mesh, _make_ul, (sh_sp, rep_sp), sh_sp),
                _jitted_smap(mesh, _proj_q, (sh_sp, rep_sp, rep_sp, g_sp), proj_out_sp))

    return _sharded_cached(key, _build)

def _trs_mask_g(arr, g_idx, g_valid, ns_i: int, conj_b: bool, *, conj_data: bool):
    if conj_b:
        v = jnp.take(arr, g_idx, axis=2, mode="clip")
        val = _apply_trs_spinor(jnp.conj(v) if conj_data else v, ns_i)
    else:
        val = arr if conj_data else jnp.conj(arr)
    return jnp.where(g_valid[None, None, :], val, jnp.zeros_like(val))

def _crc_scatter_g_mesh(mesh, ns: int, ng: int, ng_pad: int, is_conj: bool):
    import lxkit
    ns_i, ng_i, ngp_i, conj_b = int(ns), int(ng), int(ng_pad), bool(is_conj)
    def _build():
        axes, n_dev = tuple(mesh.axis_names), int(mesh.devices.size)
        g_sp, dev_sp, rep_sp = PartitionSpec(None, None, axes), PartitionSpec(axes), PartitionSpec()
        def _scatter(crc_loc, buf_loc, all_j_idx, all_valid, g_idx, g_valid):
            val = _trs_mask_g(buf_loc[0], g_idx, g_valid, ns_i, conj_b, conj_data=False)
            val_pad = jnp.pad(val, ((0, 0), (0, 0), (0, ngp_i - ng_i))) if ngp_i > ng_i else val
            g_part = lxkit.all_to_all(val_pad, axes, split_axis=2, concat_axis=0, tiled=True) if n_dev > 1 else val_pad
            return crc_loc.at[all_j_idx].add(jnp.where(all_valid[:, None, None], g_part, jnp.zeros_like(g_part)))
        return _jitted_smap(mesh, _scatter, (g_sp, dev_sp, rep_sp, rep_sp, rep_sp, rep_sp), g_sp, donate=(0,))
    return _sharded_cached(("crc_scatter_g", mesh, ns_i, ng_i, ngp_i, conj_b), _build)

def _cl_stage_strip_mesh(mesh):
    def _build():
        axes, n_dev = tuple(mesh.axis_names), int(mesh.devices.size)
        dev_sp = PartitionSpec(axes)
        def _scatter_cl(send_loc):
            return ordered_psum_scatter(send_loc[0], axes, scatter_dimension=0, tiled=True) if n_dev > 1 else send_loc[0]
        return _jitted_smap(mesh, _scatter_cl, (dev_sp,), dev_sp)
    return _sharded_cached(("cl_stage_strip", mesh), _build)

def _cl_trs_mask_mesh(mesh, ns: int, is_conj: bool):
    ns_i, conj_b = int(ns), bool(is_conj)
    def _build():
        sh_sp, rep_sp = PartitionSpec(tuple(mesh.axis_names)), PartitionSpec()
        def _mask(cl_loc, g_idx, g_valid):
            return _trs_mask_g(cl_loc, g_idx, g_valid, ns_i, conj_b, conj_data=True)
        return _jitted_smap(mesh, _mask, (sh_sp, rep_sp, rep_sp), sh_sp, donate=(0,))
    return _sharded_cached(("cl_trs_mask", mesh, ns_i, conj_b), _build)

def _apply_trs_occ_pair_mesh(mesh):
    def _build():
        axes = tuple(mesh.axis_names)
        by_q, rep_sp = PartitionSpec(axes), PartitionSpec()
        def _copy(c_loc, q_idx, k_src, k_dst, ov_m, l_of_r, r_of_ov):
            nq_loc, z0 = c_loc.shape[0], jnp.int32(0)
            q0 = _mesh_flat_rank(mesh, axes) * nq_loc
            is_owner = (q_idx >= q0) & (q_idx < q0 + nq_loc)
            qi = jnp.where(is_owner, q_idx - q0, z0)
            q_sl = lax.dynamic_index_in_dim(c_loc, qi, axis=0, keepdims=False)
            src_k, cur_dst = lax.dynamic_index_in_dim(q_sl, k_src, axis=1, keepdims=False), lax.dynamic_index_in_dim(q_sl, k_dst, axis=1, keepdims=False)
            blk = jnp.swapaxes(jnp.take(jnp.take(src_k, l_of_r, axis=1), r_of_ov, axis=2), 1, 2)
            return lax.dynamic_update_slice(c_loc, jnp.where(is_owner, cur_dst.at[:, ov_m, :].set(blk), cur_dst)[None, :, None, :, :], (qi, z0, k_dst, z0, z0))
        return _jitted_smap(mesh, _copy, (by_q, rep_sp, rep_sp, rep_sp, rep_sp, rep_sp, rep_sp), by_q, donate=(0,))
    return _sharded_cached(("trs_occ_pair_mesh", mesh), _build)

def _window_clamp(nl_tot: int, lb_w: int, m0_idx, m_real_idx):
    w = min(lb_w, nl_tot)
    start = jnp.minimum(m0_idx, jnp.int32(nl_tot - w))
    shift, pos = m0_idx - start, jnp.arange(w, dtype=jnp.int32)
    return w, start, jnp.clip(pos - shift, 0, lb_w - 1), (pos >= shift) & (pos < shift + m_real_idx)

def _window_slice_update(c_loc, c_v, q_idx, k_idx, q0, nq_loc, start, src_idx, valid, w: int):
    z0, is_owner = jnp.int32(0), (q_idx >= q0) & (q_idx < q0 + nq_loc)
    qi = jnp.where(is_owner, q_idx - q0, z0)
    cur = lax.dynamic_slice(c_loc, (qi, z0, k_idx, start, z0), (1, c_v.shape[0], 1, w, c_v.shape[2]))
    upd = jnp.where(is_owner & valid[None, None, None, :, None], jnp.take(c_v, src_idx, axis=1)[None, :, None, :, :], cur)
    return lax.dynamic_update_slice(c_loc, upd, (qi, z0, k_idx, start, z0))

def _window_slice_update_sharded(c_loc, c_v_loc, q_idx, k_idx, q0, nq_loc, start, src_idx, valid, w: int, axes, n_dev: int):
    """Stream ``lb``-sharded ``c_v_loc (n_p, lb_loc, nr)`` into ``c_loc`` with bounded <= 64 MiB gathers."""
    if n_dev <= 1:
        return _window_slice_update(c_loc, c_v_loc, q_idx, k_idx, q0, nq_loc, start, src_idx, valid, w)
    n_p_i, lb_loc_i, nr_i = int(c_v_loc.shape[0]), int(c_v_loc.shape[1]), int(c_v_loc.shape[2])
    lb_tot_i = lb_loc_i * int(n_dev)
    z0, is_owner = jnp.int32(0), (q_idx >= q0) & (q_idx < q0 + nq_loc)
    qi = jnp.where(is_owner, q_idx - q0, z0)
    one_p_bytes = lb_tot_i * nr_i * 16
    if one_p_bytes <= _SHARDED_UPDATE_GATHER_BYTES:
        p_step = max(1, min(n_p_i, int(_SHARDED_UPDATE_GATHER_BYTES // max(1, one_p_bytes))))
        n_pt = -(-n_p_i // p_step)

        def _p_tile(ti, acc):
            p0 = jnp.minimum(ti * jnp.int32(p_step), jnp.int32(n_p_i - p_step))
            tile_loc = jnp.swapaxes(lax.dynamic_slice_in_dim(c_v_loc, p0, p_step, axis=0), 0, 1)
            tile_full = jnp.swapaxes(lax.all_gather(tile_loc, axes, axis=0, tiled=True), 0, 1)
            cur = lax.dynamic_slice(acc, (qi, p0, k_idx, start, z0), (1, p_step, 1, w, nr_i))
            upd = jnp.where(is_owner & valid[None, None, None, :, None], jnp.take(tile_full, src_idx, axis=1)[None, :, None, :, :], cur)
            return lax.dynamic_update_slice(acc, upd, (qi, p0, k_idx, start, z0))

        return lax.fori_loop(jnp.int32(0), jnp.int32(n_pt), _p_tile, c_loc)

    r_step = max(1, min(nr_i, int(_SHARDED_UPDATE_GATHER_BYTES // max(1, lb_tot_i * 16))))
    n_rt = -(-nr_i // r_step)

    def _pr_tile(pi, acc_p):
        p_sl = lax.dynamic_slice_in_dim(c_v_loc, pi, 1, axis=0)

        def _r_tile(ri, acc_r):
            r0 = jnp.minimum(ri * jnp.int32(r_step), jnp.int32(nr_i - r_step))
            tile_loc = jnp.swapaxes(lax.dynamic_slice_in_dim(p_sl, r0, r_step, axis=2), 0, 1)
            tile_full = jnp.swapaxes(lax.all_gather(tile_loc, axes, axis=0, tiled=True), 0, 1)
            cur = lax.dynamic_slice(acc_r, (qi, pi, k_idx, start, r0), (1, 1, 1, w, r_step))
            upd = jnp.where(is_owner & valid[None, None, None, :, None], jnp.take(tile_full, src_idx, axis=1)[None, :, None, :, :], cur)
            return lax.dynamic_update_slice(acc_r, upd, (qi, pi, k_idx, start, r0))

        return lax.fori_loop(jnp.int32(0), jnp.int32(n_rt), _r_tile, acc_p)

    return lax.fori_loop(jnp.int32(0), jnp.int32(n_p_i), _pr_tile, c_loc)

def _update_c_q_mesh(mesh, *, sharded_lb: bool = False):
    """Lockstep donated ``shard_map`` slice update into ``c_pad (nq_pad, n_p, n_k, nl, nr)`` sharded ``P(axes)``."""
    sh_flag = bool(sharded_lb)

    def _build():
        axes, n_dev = tuple(mesh.axis_names), int(mesh.devices.size)
        by_q, rep_sp = PartitionSpec(axes), PartitionSpec()
        blk_sp = PartitionSpec(None, axes, None) if sh_flag else rep_sp
        def _upd(c_loc, c_blk, q_idx, k_idx, m0_idx, m_real_idx):
            nq_loc = c_loc.shape[0]
            lb_w = int(c_blk.shape[1]) * (n_dev if sh_flag else 1)
            w, start, src_idx, valid = _window_clamp(int(c_loc.shape[3]), lb_w, m0_idx, m_real_idx)
            q0 = _mesh_flat_rank(mesh, axes) * nq_loc
            if sh_flag:
                return _window_slice_update_sharded(c_loc, c_blk, q_idx, k_idx, q0, nq_loc, start, src_idx, valid, w, axes, n_dev)
            return _window_slice_update(c_loc, c_blk, q_idx, k_idx, q0, nq_loc, start, src_idx, valid, w)
        return _jitted_smap(mesh, _upd, (by_q, blk_sp, rep_sp, rep_sp, rep_sp, rep_sp), by_q, donate=(0,))
    cache_key = ("upd_c_q_mesh", mesh, True) if sh_flag else ("upd_c_q_mesh", mesh)
    return _sharded_cached(cache_key, _build)

def _update_c_qv_mesh(mesh, *, sharded_lb: bool = False):
    """Lockstep donated ``shard_map`` multi-vertex slice update into ``c_pad`` via one fused ``lax.scan``."""
    sh_flag = bool(sharded_lb)

    def _build():
        axes, n_dev = tuple(mesh.axis_names), int(mesh.devices.size)
        by_q, rep_sp = PartitionSpec(axes), PartitionSpec()
        blk_sp = PartitionSpec(None, None, axes, None) if sh_flag else rep_sp
        def _upd_v(c_loc, c_blk, q_idx, nq_idx, k_idx, m0_idx, m_real_idx):
            nq_loc, q0 = c_loc.shape[0], _mesh_flat_rank(mesh, axes) * c_loc.shape[0]
            lb_w = int(c_blk.shape[2]) * (n_dev if sh_flag else 1)
            w, start, src_idx, valid = _window_clamp(int(c_loc.shape[3]), lb_w, m0_idx, m_real_idx)
            if sh_flag:
                return lax.scan(
                    lambda c, args: (_window_slice_update_sharded(c, args[1], args[0] * nq_idx + q_idx, k_idx, q0, nq_loc, start, src_idx, valid, w, axes, n_dev), None),
                    c_loc, (jnp.arange(int(c_blk.shape[0]), dtype=jnp.int32), c_blk),
                )[0]
            return lax.scan(
                lambda c, args: (_window_slice_update(c, args[1], args[0] * nq_idx + q_idx, k_idx, q0, nq_loc, start, src_idx, valid, w), None),
                c_loc, (jnp.arange(int(c_blk.shape[0]), dtype=jnp.int32), c_blk),
            )[0]
        return _jitted_smap(mesh, _upd_v, (by_q, blk_sp, rep_sp, rep_sp, rep_sp, rep_sp, rep_sp), by_q, donate=(0,))
    cache_key = ("upd_c_qv_mesh", mesh, True) if sh_flag else ("upd_c_qv_mesh", mesh)
    return _sharded_cached(cache_key, _build)

def _trim_c_pad(c_pad, nq: int, nq_pad: int, n_k: int, n_p: int, mesh, *, keep_padded: bool):
    if nq_pad == nq or keep_padded:
        return c_pad
    out_spec = _unpadded_c_spec(mesh, n_k, n_p)
    slice_key = (mesh, int(nq), out_spec)
    if slice_key not in _SLICE_Q_CACHE:
        if len(_SLICE_Q_CACHE) >= 8:
            _SLICE_Q_CACHE.clear()
        _SLICE_Q_CACHE[slice_key] = _jit_slice_axis0(mesh, out_spec, nq)
    c_out = _SLICE_Q_CACHE[slice_key](c_pad)
    _safe_delete(c_pad, skip=(c_out,))
    return c_out

def split_probe_couplings(c_both, n_first: int, mesh, *, keep_padded: bool = False, consume: bool = True):
    """Split fused couplings ``(nq_eff, n_a + n_b, nk, nl, nr)`` into ``(c_a, c_b)`` on device."""
    n_a = int(n_first)
    if not isinstance(c_both, jax.Array):
        arr = np.asarray(c_both)
        return np.ascontiguousarray(arr[:, :n_a]), np.ascontiguousarray(arr[:, n_a:])
    axes, n_tot_p, n_k = tuple(mesh.axis_names), int(c_both.shape[1]), int(c_both.shape[2])
    sh, spec = getattr(c_both, "sharding", None), getattr(getattr(c_both, "sharding", None), "spec", None)
    sharded_on_q = isinstance(sh, NamedSharding) and spec is not None and len(spec) >= 1 and spec[0] is not None
    _sp = lambda np_s: (spec if sharded_on_q else PartitionSpec(axes)) if (keep_padded or sharded_on_q) else _unpadded_c_spec(mesh, n_k, np_s)
    c_a, c_b = _jit_slice_axis1(mesh, _sp(n_a), 0, n_a)(c_both), _jit_slice_axis1(mesh, _sp(n_tot_p - n_a), n_a, n_tot_p)(c_both)
    if consume:
        _safe_delete(c_both, skip=(c_a, c_b))
    return c_a, c_b

# ── Spinless TRS pairing & block planner for project_probes_sharded ──────────────────────────────────────────────────
def _plan_trs_partners(carried, row_off: int, left: tuple[int, int], right: tuple[int, int],
                       kpts: np.ndarray, kq: np.ndarray, slot_of_k, is_conj_of_k, k_par_of_k,
                       trs_g_maps: dict[int, tuple[np.ndarray, np.ndarray, bool]], n_s: int):
    (l0, l1), (r0, r1) = left, right
    nl, nr, (nq, n_k) = l1 - l0, r1 - r0, kq.shape
    trs_partner, r_of_l, l_of_r = {}, np.full(nl, -1, dtype=np.int64), np.full(nr, -1, dtype=np.int64)
    if not (n_s == 1 and n_k > 1 and np.any(is_conj_of_k)):
        return trs_partner, r_of_l, l_of_r
    rm, rs = carried.row_map, carried.row_scale
    _phys_sc = lambda a, b: (
        np.arange(row_off + a, row_off + b, dtype=np.int64) if rm is None else rm[row_off + a:row_off + b],
        np.ones(b - a, dtype=np.float64) if rs is None else rs[row_off + a:row_off + b],
    )
    (phys_l, sc_l), (phys_r, sc_r) = _phys_sc(l0, l1), _phys_sc(r0, r1)
    r_pos = {int(p): n for n, (p, s) in enumerate(zip(phys_r, sc_r)) if s == 1.0}
    l_pos = {int(p): m for m, (p, s) in enumerate(zip(phys_l, sc_l)) if s == 1.0}
    r_of_l = np.array([r_pos.get(int(p), -1) if s == 1.0 else -1 for p, s in zip(phys_l, sc_l)], dtype=np.int64)
    l_of_r = np.array([l_pos.get(int(p), -1) if s == 1.0 else -1 for p, s in zip(phys_r, sc_r)], dtype=np.int64)
    if not (np.all(l_of_r >= 0) and np.any(r_of_l >= 0)):
        return trs_partner, r_of_l, l_of_r
    diff = kpts[:, None, :] + kpts[None, :, :]
    dist = np.max(np.abs(diff - np.rint(diff)), axis=2)
    k_minus = np.argmin(dist, axis=1)
    if float(np.max(dist[np.arange(n_k), k_minus])) > 1e-6:
        return trs_partner, r_of_l, l_of_r
    k_trs_ok = np.array([
        (jm := int(k_minus[i])) != i and int(slot_of_k[i]) == int(slot_of_k[jm])
        and (bool(is_conj_of_k[i]) != bool(is_conj_of_k[jm]))
        and (kc := (i if bool(is_conj_of_k[i]) else jm)) in trs_g_maps
        and int(k_par_of_k[kc]) == (jm if kc == i else i) and trs_g_maps[kc][2]
        for i in range(n_k)
    ], dtype=bool)
    for q in range(nq):
        seen_k: set[int] = set()
        for k_i in range(n_k):
            kp_i = int(kq[q, k_i])
            k_part = int(k_minus[kp_i])
            if k_i not in seen_k and k_part != k_i and k_part not in seen_k and k_trs_ok[k_i] and k_trs_ok[kp_i] and int(kq[q, k_part]) == int(k_minus[k_i]):
                seen_k.update((k_i, k_part))
                trs_partner[(q, k_i if (bool(is_conj_of_k[k_i]) and not bool(is_conj_of_k[k_part])) else k_part)] = (
                    k_part if (bool(is_conj_of_k[k_i]) and not bool(is_conj_of_k[k_part])) else k_i
                )
    return trs_partner, r_of_l, l_of_r

def _partition_m_blocks(nl: int, lb_tot: int, trs_partner: dict, r_of_l: np.ndarray):
    if not (trs_partner and np.any(r_of_l >= 0)):
        return [(m0, min(nl, m0 + lb_tot), False) for m0 in range(0, nl, lb_tot)], []
    ov_flag = r_of_l >= 0
    cuts = [0] + [i for i in range(1, nl) if bool(ov_flag[i]) != bool(ov_flag[i - 1])] + [nl]
    runs = [(cuts[i], cuts[i + 1], bool(ov_flag[cuts[i]])) for i in range(len(cuts) - 1)]
    spans = [(m0, min(a1, m0 + lb_tot), is_ov) for a0, a1, is_ov in runs for m0 in range(a0, a1, lb_tot)] if len(runs) <= 4 else [
        (m0, min(nl, m0 + lb_tot), bool(np.all(ov_flag[m0:min(nl, m0 + lb_tot)]))) for m0 in range(0, nl, lb_tot)
    ]
    return spans, [m for m0, m1, is_ov in spans if is_ov for m in range(m0, m1)]

# ── Shared probe-driver setup & public projection drivers ────────────────────────────────────────────────────────────
def _probe_driver_setup(problem, xi, mesh, card_bytes, vertices, n_s: int, caller: str):
    """Validate vertices and unpack shared shapes/budget for :func:`project_probes` and :func:`project_probes_sharded`."""
    verts = _validate_vertices(vertices, n_s, caller)
    left, right = tuple(int(a) for a in problem.left), tuple(int(a) for a in problem.right)
    n_dev = int(mesh.devices.size)
    from .refine_face import card_bytes as agreed_card_bytes
    budget = float(agreed_card_bytes(mesh, card_bytes))
    (n_k, n_g_sph), (nq, n_p, ng_p) = np.asarray(problem.live, bool).shape, xi.shape
    nq_tot = len(verts) * nq
    return verts, left, right, n_dev, budget, n_k, n_g_sph, nq, n_p, ng_p, nq_tot, -(-nq_tot // n_dev) * n_dev

def project_probes_sharded(problem, qpts, probe_miller, xi, *, fft_grid, mesh, keep_padded: bool = False,
                           card_bytes: float | None = None, vertices: tuple[int, ...] = (0,)):
    """Lockstep, zero-``io_callback``, G-sharded ``all_to_all`` probe projection for :class:`ShardedCarriedBands`."""
    carried, row_off, _, slot_of_k, is_conj_of_k, k_par_of_k = problem.read_psi_G.sharded_carrier
    n_s = int(carried.n_s)
    verts, left, right, n_dev, budget, n_k, n_g_sph, nq, n_p, ng_p, nq_tot, nq_pad = _probe_driver_setup(
        problem, xi, mesh, card_bytes, vertices, n_s, "project_probes_sharded",
    )
    (l0, l1), (r0, r1), n_v, multi_v, axes = left, right, len(verts), (verts != (0,)), tuple(mesh.axis_names)
    nl, nr = l1 - l0, r1 - r0
    miller, live = np.asarray(problem.miller), np.asarray(problem.live, bool)
    kpts, kq = np.asarray(problem.kpts, dtype=np.float64), np.asarray(problem.kq, dtype=np.int32)
    shape_c = (nq_pad, n_p, n_k, nl, nr)
    by_ax_sp = PartitionSpec(axes)
    if nl == 0 or nr == 0 or nq == 0 or n_p == 0:
        return _trim_c_pad(_jit_zeros(mesh, by_ax_sp, shape_c, "complex128")(), nq_tot, nq_pad, n_k, n_p, mesh, keep_padded=keep_padded)

    grid, kinv, supports, i_s_h, a_l_h, a_r_h = _probe_box_tables(miller, live, kpts, kq, qpts, probe_miller, fft_grid)
    m_r, ng_pad = int(np.prod(grid)), -(-n_g_sph // n_dev) * n_dev
    lb_loc, pb, nbt, xi_stage_p = _plan_sharded_probe_batches(nl, nr, n_p, n_s, m_r, ng_pad, ng_p, n_dev, budget, n_v=n_v)
    lb_tot = lb_loc * n_dev
    make_w_fn, make_ul_fn, proj_q_fn = _sharded_probe_kernels(
        mesh, grid, supports, n_s, n_g_sph, ng_pad, lb_loc, pb, nbt, n_p, nr, xi_stage_p=xi_stage_p, vertices=verts,
    )
    sh_by_ax, rep = NamedSharding(mesh, PartitionSpec(axes)), NamedSharding(mesh, PartitionSpec())
    _put_rep = lambda a: device_put_process_local(np.ascontiguousarray(a), rep)
    _i32 = lambda v: device_put_process_local_cached(np.int32(v), rep)
    n_tot_p = nbt * pb
    n_xi_strips = -(-n_tot_p // xi_stage_p)
    xi_flat = np.zeros((nq, n_xi_strips * xi_stage_p, ng_p), dtype=np.complex128)
    xi_flat[:, :n_p] = xi
    xi_strips = xi_flat.reshape(nq, n_xi_strips, xi_stage_p, ng_p)

    trs_g_maps = {
        ki: _trs_g_gather_map(miller[int(k_par_of_k[ki])], live[int(k_par_of_k[ki])], kpts[int(k_par_of_k[ki])], miller[ki], live[ki], kpts[ki])
        for ki in range(n_k) if bool(is_conj_of_k[ki])
    }
    trs_partner, r_of_l, l_of_r = _plan_trs_partners(carried, row_off, left, right, kpts, kq, slot_of_k, is_conj_of_k, k_par_of_k, trs_g_maps, n_s)
    m_blocks, ov_m_skipped = _partition_m_blocks(nl, lb_tot, trs_partner, r_of_l)

    local_devs = [(i, d) for i, d in enumerate(mesh.devices.flat) if d.process_index == jax.process_index()]
    ord_to_di = {oi: di for di, oi in enumerate(carried.local_ords)}
    rpd, rm, rs = int(carried.rows_per_dev), carried.row_map, carried.row_scale
    def _row_owner(log_r: int) -> tuple[int, int, float]:
        phys_r = int(rm[log_r]) if rm is not None else log_r
        return phys_r // rpd, phys_r % rpd, (float(rs[log_r]) if rs is not None else 1.0)
    right_by_dev: list[list[tuple[int, int, float]]] = [[] for _ in range(n_dev)]
    for j in range(nr):
        owner, loc_r, sc_r = _row_owner(row_off + r0 + j)
        right_by_dev[owner].append((j, loc_r, sc_r))
    m_max_r = max((len(v) for v in right_by_dev), default=0)
    r_ch = max(1, min(m_max_r, int(_SHARDED_STAGE_BYTES // max(1, n_s * ng_pad * 16)))) if m_max_r > 0 else 1
    cl_strip_fn = _cl_stage_strip_mesh(mesh)
    g_step_cl = max(1, min(n_g_sph, int(_SHARDED_STAGE_BYTES // max(1, lb_tot * n_s * 16))))
    hoist_w_all = (nq * nbt * pb * m_r * 16) <= int(0.18 * budget)
    hoist_cr_all = (n_k * nr * n_s * (ng_pad // n_dev) * 16) <= int(0.20 * budget)
    upd_fn, nq_d = (
        (_update_c_qv_mesh(mesh, sharded_lb=True), _i32(nq))
        if multi_v else (_update_c_q_mesh(mesh, sharded_lb=True), None)
    )

    i_s_d = dummy_g_idx_d = c_pad = result = None
    w_q_list, cr_all = [], []
    cl_d = u_l = c_blk = w_q_tmp = ir_qd = il_kd = crc_kp = None

    def _put_dev_rows(k_data, entries_by_oi, width: int, g0_s: int, g1_s: int, strip_w: int):
        gw, shards = g1_s - g0_s, []
        for oi, dev in local_devs:
            di = ord_to_di[oi]
            buf = np.zeros((1, width, n_s, strip_w), dtype=np.complex128)
            for dst_r, loc_r, sc in entries_by_oi[oi]:
                row_v = k_data[di * rpd + loc_r, :, g0_s:g1_s]
                buf[0, dst_r, :, :gw] = row_v * sc if sc != 1.0 else row_v
            shards.append((dev, buf))
        return put_local_device_shards((n_dev, width, n_s, strip_w), sh_by_ax, shards)

    def _put_trs_mask(k_idx: int, is_c: bool):
        if is_c:
            g_idx_h, g_val_h, _ = trs_g_maps[k_idx]
            g_idx = _put_rep(g_idx_h)
            try:
                return g_idx, _put_rep(g_val_h)
            except BaseException:
                _safe_delete(g_idx)
                raise
        return dummy_g_idx_d, _put_rep(live[k_idx])

    def _stage_make_w_q(q_idx: int):
        parts, w_cat = [], None
        try:
            for st in range(n_xi_strips):
                xb_d = _put_rep(xi_strips[q_idx, st])
                try:
                    parts.append(make_w_fn(xb_d, i_s_d))
                finally:
                    _safe_delete(xb_d)
            if len(parts) == 1 and xi_stage_p == pb and nbt == 1:
                w_out = parts[0][None]
            elif xi_stage_p == pb:
                w_out = jnp.stack(parts, axis=0)
            else:
                w_cat = parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=0)
                w_out = w_cat[:n_tot_p].reshape((nbt, pb) + tuple(int(g) for g in grid))
            _safe_delete(w_cat, skip=(w_out, *parts))
            _safe_delete(parts, skip=(w_out,))
            return w_out
        except BaseException:
            _safe_delete(w_cat, parts)
            raise

    def _stage_crc_kp(kp: int):
        sl_kp, is_c, crc_d, g_idx_d, g_val_d, ok = int(slot_of_k[kp]), bool(is_conj_of_k[kp]), None, None, None, False
        try:
            crc_d = _jit_zeros(mesh, PartitionSpec(None, None, axes), (nr, n_s, ng_pad), "complex128")()
            scatter_fn = _crc_scatter_g_mesh(mesh, n_s, n_g_sph, ng_pad, is_c)
            g_idx_d, g_val_d = _put_trs_mask(kp, is_c)
            for c0 in range(0, m_max_r, r_ch):
                all_j, all_v = np.zeros(n_dev * r_ch, dtype=np.int32), np.zeros(n_dev * r_ch, dtype=bool)
                for d in range(n_dev):
                    for t_i, (j_dst, _, _) in enumerate(right_by_dev[d][c0:c0 + r_ch]):
                        all_j[d * r_ch + t_i], all_v[d * r_ch + t_i] = j_dst, True
                entries = {oi: [(t_i, loc_r, sc_r) for t_i, (_, loc_r, sc_r) in enumerate(right_by_dev[oi][c0:c0 + r_ch])] for oi, _ in local_devs}
                buf_arr = j_d = v_d = None
                try:
                    buf_arr = _put_dev_rows(carried.local_data[sl_kp], entries, r_ch, 0, n_g_sph, n_g_sph)
                    j_d = _put_rep(all_j)
                    v_d = _put_rep(all_v)
                    crc_d = scatter_fn(crc_d, buf_arr, j_d, v_d, g_idx_d, g_val_d)
                finally:
                    _safe_delete(buf_arr, j_d, v_d)
            ok = True
            return crc_d
        finally:
            _safe_delete(g_idx_d, g_val_d, skip=(dummy_g_idx_d,))
            if not ok:
                _safe_delete(crc_d)

    def _stage_cl_block(k_l: int, m0: int, m1: int):
        sl_kl, is_c = int(slot_of_k[k_l]), bool(is_conj_of_k[k_l])
        loc_entries: dict[int, list[tuple[int, int, float]]] = {oi: [] for oi, _ in local_devs}
        for j in range(m1 - m0):
            owner, loc_r, sc_l = _row_owner(row_off + l0 + m0 + j)
            if owner in loc_entries:
                loc_entries[owner].append((j, loc_r, sc_l))
        parts, cl_cat, cl_raw, g_idx_d, g_val_d, ok = [], None, None, None, None, False
        try:
            strip_w = n_g_sph if g_step_cl >= n_g_sph else g_step_cl
            for g0_s in range(0, n_g_sph, strip_w):
                send_arr = _put_dev_rows(carried.local_data[sl_kl], loc_entries, lb_tot, g0_s, min(n_g_sph, g0_s + strip_w), strip_w)
                try:
                    parts.append(cl_strip_fn(send_arr))
                finally:
                    _safe_delete(send_arr)
            if len(parts) == 1:
                cl_raw = parts.pop()
            else:
                cl_cat = jnp.concatenate(parts, axis=2)
                _safe_delete(parts); parts.clear()
                cl_raw = cl_cat[:, :, :n_g_sph] if cl_cat.shape[2] > n_g_sph else cl_cat
                _safe_delete(cl_cat, skip=(cl_raw,)); cl_cat = None
            g_idx_d, g_val_d = _put_trs_mask(k_l, is_c)
            cl_out = _cl_trs_mask_mesh(mesh, n_s, is_c)(cl_raw, g_idx_d, g_val_d)
            ok = True
            return cl_out
        finally:
            _safe_delete(parts)
            _safe_delete(g_idx_d, g_val_d, skip=(dummy_g_idx_d,))
            if not ok:
                _safe_delete(cl_cat, cl_raw)

    def _build_ul(k_l: int, m0: int, m1: int, il_cur):
        nonlocal cl_d, u_l
        cl_d = _stage_cl_block(k_l, m0, m1)
        u_l = make_ul_fn(cl_d, il_cur)
        _safe_delete(cl_d); cl_d = None

    def _proj_store(w_q_cur, ir_cur, crc_cur, q_d, k_d, m0_d, m_real_d):
        nonlocal c_pad, c_blk
        c_blk = proj_q_fn(u_l, w_q_cur, ir_cur, crc_cur)
        c_pad = upd_fn(c_pad, c_blk, q_d, nq_d, k_d, m0_d, m_real_d) if multi_v else upd_fn(c_pad, c_blk, q_d, k_d, m0_d, m_real_d)
        _safe_delete(c_blk); c_blk = None

    try:
        i_s_d = _put_rep(i_s_h)
        if hoist_w_all:
            for q in range(nq):
                w_q_list.append(_stage_make_w_q(q))
        dummy_g_idx_d = _put_rep(np.zeros(n_g_sph, dtype=np.int32))
        if hoist_cr_all:
            for kp in range(n_k):
                cr_all.append(_stage_crc_kp(kp))
        c_pad = _jit_zeros(mesh, by_ax_sp, shape_c, "complex128")()

        if hoist_cr_all:
            for k_l in range(n_k):
                il_kd, k_d = None, _i32(k_l)
                for m0, m1, is_ov in m_blocks:
                    q_active = [q for q in range(nq) if not (is_ov and (q, k_l) in trs_partner)]
                    if not q_active:
                        continue
                    if il_kd is None:
                        il_kd = _put_rep(a_l_h[k_l])
                    _build_ul(k_l, m0, m1, il_kd)
                    m0_d, m_real_d = _i32(m0), _i32(m1 - m0)
                    for q in q_active:
                        kp = int(kq[q, k_l])
                        ir_qd = _put_rep(a_r_h[q, kp])
                        w_q = w_q_list[q] if hoist_w_all else (w_q_tmp := _stage_make_w_q(q))
                        _proj_store(w_q, ir_qd, cr_all[kp], _i32(q), k_d, m0_d, m_real_d)
                        _safe_delete(w_q_tmp, ir_qd); w_q_tmp = ir_qd = None
                    _safe_delete(u_l); u_l = None
                _safe_delete(il_kd); il_kd = None
            _safe_delete(cr_all); cr_all.clear()
        else:
            for kp in range(n_k):
                crc_kp = None
                for q in range(nq):
                    k_l = int(kinv[q, kp])
                    active_blks = [(m0, m1) for m0, m1, is_ov in m_blocks if not (is_ov and (q, k_l) in trs_partner)]
                    if not active_blks:
                        continue
                    if crc_kp is None:
                        crc_kp = _stage_crc_kp(kp)
                    il_kd = _put_rep(a_l_h[k_l])
                    ir_qd = _put_rep(a_r_h[q, kp])
                    w_q = w_q_list[q] if hoist_w_all else (w_q_tmp := _stage_make_w_q(q))
                    q_d, k_d = _i32(q), _i32(k_l)
                    for m0, m1 in active_blks:
                        _build_ul(k_l, m0, m1, il_kd)
                        _proj_store(w_q, ir_qd, crc_kp, q_d, k_d, _i32(m0), _i32(m1 - m0))
                        _safe_delete(u_l); u_l = None
                    _safe_delete(w_q_tmp, il_kd, ir_qd); w_q_tmp = il_kd = ir_qd = None
                _safe_delete(crc_kp); crc_kp = None

        if trs_partner and ov_m_skipped:
            ov_m_arr = np.ascontiguousarray(ov_m_skipped, dtype=np.int32)
            _put_tbl = lambda a: (device_put_process_local_cached(a, rep), False) if a.nbytes <= 65536 else (_put_rep(a), True)
            tbls = []
            try:
                for arr in (np.ascontiguousarray(l_of_r, dtype=np.int32), ov_m_arr, np.ascontiguousarray(r_of_l[ov_m_arr], dtype=np.int32)):
                    tbls.append(_put_tbl(arr))
                copy_fn = _apply_trs_occ_pair_mesh(mesh)
                for (q, k_dst), k_src in sorted(trs_partner.items()):
                    c_pad = copy_fn(c_pad, _i32(q), _i32(k_src), _i32(k_dst), tbls[1][0], tbls[0][0], tbls[2][0])
            finally:
                for arr_d, owned in tbls:
                    if owned:
                        _safe_delete(arr_d)

        _safe_delete(dummy_g_idx_d, w_q_list, i_s_d); w_q_list.clear()
        dummy_g_idx_d = i_s_d = None
        result = _trim_c_pad(c_pad, nq_tot, nq_pad, n_k, n_p, mesh, keep_padded=keep_padded)
        return result
    finally:
        _safe_delete(cl_d, u_l, c_blk, w_q_tmp, ir_qd, il_kd, crc_kp, cr_all, w_q_list, dummy_g_idx_d, i_s_d)
        _safe_delete(c_pad, skip=(result,))

def project_probes(problem, qpts, probe_miller, xi, *, fft_grid, mesh, batch=None, keep_padded: bool = False,
                   card_bytes: float | None = None, vertices: tuple[int, ...] = (0,)):
    """Couplings ``c (n_v * n_q, P, n_k, L, B) complex128`` of probes ``xi (n_q, P, n_g)`` (Eq. 6)."""
    _validate_vertices(vertices, None, "project_probes")
    if getattr(problem.read_psi_G, "sharded_carrier", None) is not None:
        return project_probes_sharded(problem, qpts, probe_miller, xi, fft_grid=fft_grid, mesh=mesh,
                                      keep_padded=keep_padded, card_bytes=card_bytes, vertices=vertices)
    n_band, n_s = _psi_shape_cached(problem)[:2]
    verts, left, right, n_dev, budget, n_k, n_g_sph, nq, n_p, ng, nq_tot, nq_pad = _probe_driver_setup(
        problem, xi, mesh, card_bytes, vertices, n_s, "project_probes",
    )
    nl, nk_pad = left[1] - left[0], -(-n_k // n_dev) * n_dev
    (grid, dev_cr, dev_cl, hoist_ul_raw, supports,
     kps_d, kinv_d, ar_d, kq_d, is_d, il_sh, il_rep) = _get_probe_tables_dev(
        problem, qpts, probe_miller, fft_grid, mesh, n_k, nk_pad, nq, nq_pad, left, right, n_s, n_g_sph, budget, n_v=len(verts),
    )

    m_r, eff_block = int(np.prod(grid)), min(_BLOCK_BYTES, 0.28 * budget)
    prod_budget = max(64 << 20, min(int(min(_BATCH_BYTES, 0.14 * budget)), budget // 4))
    if batch is None:
        lb, nlb, pb, nbt = _blocks(nl, nq, n_s, m_r, n_p)
        per_band = 2 * nq * n_s * m_r * 16
        if lb * per_band > eff_block:
            lb, nlb = _ceil_split(nl, eff_block // per_band)
        if pb * lb * n_s * m_r * 16 > prod_budget:
            pb, nbt = _ceil_split(n_p, prod_budget // max(1, lb * n_s * m_r * 16))
    else:
        lb, nlb, (pb, nbt) = nl, 1, _ceil_split(n_p, int(batch))

    hoist_ul, hoist_ul_blk = bool(hoist_ul_raw and nlb == 1), False
    if (not hoist_ul) and dev_cr and dev_cl and nq > 1 and n_p <= 16:
        lb_h = int((_UL_BLK_HOIST_HBM_FRACTION * budget) // max(1, n_k * n_s * m_r * 16))
        if lb_h >= 1 and -(-nl // min(lb, lb_h)) <= 2:
            hoist_ul_blk = True
            if lb_h < lb:
                lb, nlb = _ceil_split(nl, lb_h)
                if batch is None and nbt > 1:
                    pb, nbt = _ceil_split(n_p, prod_budget // max(1, lb * n_s * m_r * 16))

    shard_cl = bool((hoist_ul or hoist_ul_blk) and dev_cl)
    xi_b = np.zeros((nq, nbt * pb, ng), np.complex128)
    xi_b[:, :n_p] = xi
    hoist_w, rep = (nq * nbt * pb * m_r * 16) <= int(_W_HOIST_HBM_FRACTION * budget), NamedSharding(mesh, PartitionSpec())
    xi_reshaped = np.ascontiguousarray(xi_b.reshape(nq, nbt, pb, ng))
    if xi_reshaped.nbytes <= (512 << 20):
        xi_d = device_put_process_local(xi_reshaped, rep)
    else:
        q_step, xi_parts = max(1, int((512 << 20) // max(1, nbt * pb * ng * 16))), []
        try:
            for q0 in range(0, nq, q_step):
                xi_parts.append(device_put_process_local(np.ascontiguousarray(xi_reshaped[q0:min(nq, q0 + q_step)]), rep))
            xi_d = jnp.concatenate(xi_parts, axis=0)
        finally:
            _safe_delete(xi_parts)

    c_pad = result = None
    try:
        cr_arg, cl_arg = _get_probe_c_dev(problem, mesh, kps_d, n_k, nk_pad, left, right, n_band, n_s, n_g_sph, budget, dev_cr, shard_cl, dev_cl)
        f = _kernel(problem.read_psi_G, mesh, grid, (n_k, n_band, n_s, n_g_sph), left, right, nq, nq_pad, nbt, pb, n_p,
                    lb, nlb, hoist_w, hoist_ul, dev_cr, dev_cl, hoist_ul_blk=hoist_ul_blk, supports=supports, vertices=verts)
        c_pad = f(kps_d, kinv_d, ar_d, kq_d, xi_d, is_d, il_sh if (shard_cl and n_dev > 1) else il_rep, cr_arg, cl_arg)
    finally:
        _safe_delete(xi_d)
    try:
        result = _trim_c_pad(c_pad, nq_tot, nq_pad, n_k, n_p, mesh, keep_padded=keep_padded)
        return result
    finally:
        _safe_delete(c_pad, skip=(result,))
