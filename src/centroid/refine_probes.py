"""Coulomb-coloured probes of the pair-density space for the refinement objective.

The trace ``tr[(1 - Pi_q) V_q]``, ``V_q = Z_q^dag v_q Z_q``, is estimated from probe fields
``w_p(r) = sum_G xi[q, p, G] exp(2 pi i (q + G) . r)`` whose covariance is ``diag(v_q(G))``: with the couplings
``c_p[P] = <rho_P | w_p>`` one has ``E[sum_p c_p c_p^dag] = V_q`` (Eqs. 6-7).  ``draw_probes`` draws ``xi`` (host);
``project_probes`` is the mesh program that projects them onto the pair densities.  The interaction ``v_q(G)`` is
data (``sqrt_v``, from the ``vcoul`` service, head and truncation as GW uses them): no Coulomb formula lives here.

Roofline & zero-re-read design:
  1. Hoist probe IFFTs ``w(q, p, r)`` OUT of ``one_kp`` (eliminates ``nk / P`` x redundant probe IFFTs).
  2. Hoist left-window IFFTs ``u_l(k, r)`` ONCE across all ``q`` (on IBZ parents when ``ibz_table`` is exact,
     sharded across devices + ``all_gather`` when ``n_dev > 1``).
  3. Share ``_RESIDENT`` / ``_RESIDENT_K`` for full-BZ so ``WFN.h5`` is NEVER re-read during ``project_probes`` or refinement.
  4. Canonical ``kps = [0..nk_pad)`` with zero-padded ``k >= nk`` slots (zero Lustre reads on padded ranks)
     and mesh ``lax.all_to_all`` directly into ``by_q`` sharding (zero GPU-0 gather).
"""
from __future__ import annotations

from functools import lru_cache
import sys
from typing import Callable, NamedTuple

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax, shard_map
from jax.experimental import io_callback
from jax.sharding import NamedSharding, PartitionSpec

from common.collectives import (
    device_put_process_local, device_put_process_local_cached, ordered_psum, ordered_psum_scatter,
)
from common.sphere_fft import SphereBoxPlan

RIDGE_REL = 1e-9    # lambda_q = RIDGE_REL tr(G_q) / N
_G_PACK_OFF = np.int64(1 << 20)


class RefineProblem(NamedTuple):
    """Everything the refinement objective & probes need besides the points (``n_k`` k, ``n_q`` q, ``P`` probes).

    read_psi_G : host ``k -> (n_band, n_s, n_G) complex128``, pad slots 0, band axis = hull of the two windows,
        normalised to ``sum_G |c|^2 = 1``; called behind ``io_callback`` once per k per problem.
    miller (n_k, n_G, 3) int32 signed Miller indices;  live (n_k, n_G) bool.
    kpts (n_k, 3) float64 crystal: the exact grid nodes;  kq (n_q, n_k) int32 index of ``k + q``.
    couplings : (n_q, P, n_k, L, B) complex128 (Eq. 6), numpy or a jax array on the mesh; None for a problem used
        only by ``refine_probes.project_probes``.
    q_weight (n_q,) float64 star multiplicities (ones on the full grid).
    left, right : half-open band windows ``[lo, hi)`` on the band axis of ``read_psi_G``; ``L``, ``B`` their sizes.
    n_occ : right bands with index ``< n_occ`` are occupied (the projector ``D`` of ``J_x``).
    ridge_rel : ``lambda_q = ridge_rel tr(G_q) / N`` (``RIDGE_REL``).
    sym_group : optional ``(R, Rinv, tau, avec)`` metadata.
    energies : optional ``(n_k, n_band) float64`` band eigenvalues (Ry).
    k_hint : optional ``(irr_idx_k, sym_idx_k)`` hint from ``SymMaps``.
    trs_allowed : whether time-reversal symmetry is authorized (from ``SymMaps.trs_allowed``).
    q_vertex : optional ``(n_q,) int32`` Lorentz vertex index per q-slot (``0`` charge, ``1..3`` current
        ``alpha^{1,2,3}``; ``None`` means all ``0`` charge).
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
    """``value`` J (Eq. 5), ``j_v`` (Eq. 3), ``j_x`` (Eq. 4): floats, dimensionless; ``grad (N, 3) float64`` dJ/du
    (crystal), the same on every rank; optional ``band_caps (n_k, L, 3) float64`` per-band exchange sums."""
    value: float
    j_v: float
    j_x: float
    grad: np.ndarray
    band_caps: np.ndarray | None = None


def _pack_g_int64(g_arr):
    """Pack integer 3D G-vectors ``(ng, 3)`` into signed int64 keys (valid for ``|g_a| < 2^20``)."""
    g = np.asarray(g_arr, dtype=np.int64)
    return (((g[:, 0] + _G_PACK_OFF) << np.int64(42))
            | ((g[:, 1] + _G_PACK_OFF) << np.int64(21))
            | (g[:, 2] + _G_PACK_OFF))


def _g_bounds_from_miller(miller, live) -> tuple[int, int, int]:
    """Static integer axis bounds ``(hx, hy, hz) = max |miller|`` over live G-vectors."""
    safe = np.where(np.asarray(live, bool)[..., None], np.asarray(miller, np.int64), 0)
    if safe.size == 0:
        return (0, 0, 0)
    return tuple(int(x) for x in np.abs(safe).reshape(-1, 3).max(axis=0))


def _rank_hbm_budget_bytes(mesh) -> int:
    """Collectively agreed per-device HBM/RAM budget in bytes (generalizes across CUDA, ROCm, and CPU)."""
    from common.collectives import all_gather_processes
    from common.gpu_utils import device_budget_bytes, get_host_memory_total_gb

    explicit_budget = int(device_budget_bytes() or 0)
    devs = [d for d in mesh.devices.flat if d.process_index == jax.process_index()] or list(jax.local_devices())
    limits = []
    for d in devs:
        stats = (d.memory_stats() or {}) if hasattr(d, "memory_stats") else {}
        lim = int(stats.get("bytes_limit") or 0)
        if lim > 0:
            limits.append(lim)
    if explicit_budget > 0:
        local_lim = min(explicit_budget, min(limits)) if limits else explicit_budget
    elif limits:
        local_lim = min(limits)
    else:
        host_gb = float(get_host_memory_total_gb() or 0.0)
        local_lim = int(host_gb * 1e9) // max(1, len(devs)) if host_gb > 0.0 else (1 << 34)
    gathered = np.asarray(all_gather_processes(np.array([float(local_lim)], dtype=np.float64)), dtype=np.float64)
    return max(1, int(np.min(gathered)))


def _smooth_box(n: int) -> int:
    """Smallest integer ``>= max(1, n)`` with prime factors in ``{2, 3, 5, 7}``."""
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
    """``kinv (n_q, n_k) int32``, ``kinv[q, k]`` = the index of ``k - q`` (``kq[q, kinv[q, k]] == k``).

    Refuses (``GATE refine_kq_table``) a ``kq (n_q, n_k)`` row that is not a permutation of the k points.
    """
    kq = np.asarray(kq, np.int64)
    kinv = np.argsort(kq, axis=1)
    if not np.array_equal(np.take_along_axis(kq, kinv, axis=1), np.broadcast_to(np.arange(kq.shape[1]), kq.shape)):
        bad = int(np.flatnonzero([len(set(r)) != len(r) or set(r) != set(range(len(r))) for r in kq.tolist()])[0])
        raise ValueError(f"GATE refine_kq_table: got kq[{bad}] = {kq[bad].tolist()}; want a permutation of the "
                         f"{kq.shape[1]} k points for every q; why: every k needs its partner k + q and k - q on the "
                         "full grid; fix: build kq from the exact grid nodes (refine_stage.grid_kpoints).")
    return kinv.astype(np.int32)


_PSI_SHAPE_CACHE: dict = {}
_RESIDENT: dict = {}
_RESIDENT_K: dict = {}


def _load_psi_indices(read_psi_G, idx_np: np.ndarray, nk: int, shape, mesh, spec: PartitionSpec):
    """Pull ``psi(G)`` for ``idx_np`` onto ``mesh`` with sharding ``spec`` via ``io_callback(read_psi_G)``."""
    shape_t = tuple(int(a) for a in shape)
    sds = jax.ShapeDtypeStruct(shape_t, jnp.complex128)
    zero_k = np.zeros(shape_t, dtype=np.complex128)
    local_cache: dict[int, np.ndarray] = {}

    def fetch(k):
        ki = int(k)
        if ki >= nk:
            return zero_k
        arr = local_cache.get(ki)
        if arr is None:
            arr = np.asarray(read_psi_G(ki), dtype=np.complex128)
            local_cache[ki] = arr
        return arr

    idx_d = device_put_process_local(np.asarray(idx_np, dtype=np.int32), NamedSharding(mesh, spec))
    out = jax.jit(shard_map(
        lambda ks_loc: lax.map(lambda k: io_callback(fetch, sds, k, ordered=False), ks_loc),
        mesh=mesh, in_specs=(spec,), out_specs=spec, check_vma=False))(idx_d)
    local_cache.clear()
    return out


def load_psi_resident(read_psi_G, n_k: int, shape, mesh):
    """Pull ``psi(G)`` of every k onto every device of ``mesh`` once via ``io_callback(read_psi_G)``."""
    return _load_psi_indices(read_psi_G, np.arange(n_k, dtype=np.int32), n_k, shape, mesh, PartitionSpec())


def _psi_shape_cached(problem: RefineProblem) -> tuple[int, int, int]:
    """1-slot cached ``(n_band, n_s, n_G)`` of ``problem.read_psi_G`` (zero host re-read on warm calls)."""
    fn = problem.read_psi_G
    key = id(fn)
    hit = _PSI_SHAPE_CACHE.get(key)
    if hit is not None and hit[0] is fn:
        return hit[1]
    preset = getattr(fn, "psi_shape", None)
    if preset is not None:
        shape = tuple(int(a) for a in preset)
        _PSI_SHAPE_CACHE.clear()
        _PSI_SHAPE_CACHE[key] = (fn, shape)
        return shape
    for cache in (_RESIDENT, _RESIDENT_K):
        for entry in cache.values():
            if entry[0] is fn:
                shape = entry[3]
                _PSI_SHAPE_CACHE.clear()
                _PSI_SHAPE_CACHE[key] = (fn, shape)
                return shape
    shape = tuple(int(a) for a in np.shape(fn(0)))
    _PSI_SHAPE_CACHE.clear()
    _PSI_SHAPE_CACHE[key] = (fn, shape)
    return shape


def _resident_psi_cached(problem: RefineProblem, mesh):
    """Return already-cached replicated device ``psi`` for ``(problem.read_psi_G, mesh)`` if hot, else ``None``."""
    hit = _RESIDENT.get((id(problem.read_psi_G), mesh))
    return hit[1][0] if (hit is not None and hit[0] is problem.read_psi_G) else None


def _resident_k_psi_cached(problem: RefineProblem, mesh, nk_pad: int):
    """Return already-cached k-sharded device ``psi`` for ``(problem.read_psi_G, mesh, nk_pad)`` if hot."""
    hit = _RESIDENT_K.get((id(problem.read_psi_G), mesh, int(nk_pad)))
    return hit[1][0] if (hit is not None and hit[0] is problem.read_psi_G) else None


def _resident(problem: RefineProblem, mesh):
    """1-slot cached device-resident ``((psi, miller_safe, live, kpts), g_bounds, (n_band, n_s, n_G))``."""
    key = (id(problem.read_psi_G), mesh)
    hit = _RESIDENT.get(key)
    if hit is None or hit[0] is not problem.read_psi_G:
        _RESIDENT.clear()
        rep = NamedSharding(mesh, PartitionSpec())
        nk = len(problem.live)
        shape = _psi_shape_cached(problem)
        n_dev = int(mesh.devices.size)
        nk_pad = -(-nk // n_dev) * n_dev
        psi_k = _resident_k_psi_cached(problem, mesh, nk_pad)
        if psi_k is not None:
            psi = _jit_slice_axis0(mesh, PartitionSpec(), nk)(psi_k)
            _RESIDENT_K.clear()
        else:
            psi = load_psi_resident(problem.read_psi_G, nk, shape, mesh)
        live_np = np.asarray(problem.live, dtype=bool)
        miller_safe = np.where(live_np[..., None], np.asarray(problem.miller, dtype=np.int32), np.int32(0))
        g_bounds = _g_bounds_from_miller(miller_safe, live_np)
        tables = tuple(device_put_process_local(np.asarray(a, dt), rep) for a, dt in
                       ((miller_safe, np.int32), (live_np, bool), (problem.kpts, np.float64)))
        hit = _RESIDENT[key] = (problem.read_psi_G, (psi,) + tables, g_bounds, shape)
    return hit[1], hit[2], hit[3]


def _resident_k_sharded(problem: RefineProblem, mesh, nk_pad: int):
    """1-slot k-sharded ``(psi_k, miller_k, live_k, kpts_k)`` pulled via ``io_callback`` per local k shard."""
    key = (id(problem.read_psi_G), mesh, int(nk_pad))
    hit = _RESIDENT_K.get(key)
    if hit is not None and hit[0] is problem.read_psi_G:
        return hit[1], hit[2], hit[3]
    _RESIDENT_K.clear()
    axes = tuple(mesh.axis_names)
    by_k_spec = PartitionSpec(axes)
    by_k = NamedSharding(mesh, by_k_spec)
    nk = len(problem.live)
    shape = _psi_shape_cached(problem)
    live_np = np.asarray(problem.live, dtype=bool)
    miller_safe = np.where(live_np[..., None], np.asarray(problem.miller, dtype=np.int32), np.int32(0))
    g_bounds = _g_bounds_from_miller(miller_safe, live_np)
    kpad = int(nk_pad) - nk
    psi_rep = _resident_psi_cached(problem, mesh)
    if psi_rep is not None:
        psi_pad = (_jit_slice_4d_k_b(mesh, by_k_spec, None, None, None, kpad=kpad)(psi_rep)
                   if kpad > 0 else device_put_process_local(psi_rep, by_k))
    else:
        psi_pad = _load_psi_indices(problem.read_psi_G, np.arange(nk_pad, dtype=np.int32), nk, shape, mesh, by_k_spec)
    tables = tuple(
        device_put_process_local(np.ascontiguousarray(_pad0_np(np.asarray(a, dt), kpad)), by_k)
        for a, dt in ((miller_safe, np.int32), (live_np, bool), (problem.kpts, np.float64)))
    pack = (psi_pad,) + tables
    _RESIDENT_K[key] = (problem.read_psi_G, pack, g_bounds, shape)
    return pack, g_bounds, shape


def release_refine_caches() -> None:
    """Release all module-level GPU/host refinement caches (resident psi, probes, and descent)."""
    for cache in (_RESIDENT, _RESIDENT_K, _PSI_SHAPE_CACHE):
        cache.clear()
    release_probe_caches()
    pkg = __package__ or "centroid"
    rd = sys.modules.get(f"{pkg}.refine_descent")
    if rd is not None and hasattr(rd, "release_descent_caches"):
        rd.release_descent_caches()

_STREAM = 777       # offset of the generator seed: the stream of the measured runs of the speed campaign
_BATCH_BYTES = 5_000_000_000
_BLOCK_BYTES = 12e9  # left-band boxes held at once per device (box and its transform, every q of the k): CrI3 at
                     # 80 x 80 x 250, 144 left bands, 9 q (a file without stored operations) needed 119 GB compiled
_W_HOIST_HBM_FRACTION = 0.15
_UL_HOIST_HBM_FRACTION = 0.20
_UL_BLK_HOIST_HBM_FRACTION = 0.15
_CL_DEV_HBM_FRACTION = 0.10
_CR_DEV_HBM_FRACTION = 0.15

_KERNEL: dict = {}          # 1-slot: projection program of the present reader, mesh and shapes
_PROBE_C_CACHE: dict = {}   # 1-slot: cached device-resident (cr_arg, cl_arg)
_PROBE_TBL_CACHE: dict = {} # 1-slot: cached device probe index tables
_SLICE_Q_CACHE: dict = {}   # bounded jitted slice c_pad[:nq] when nq % n_dev != 0 and keep_padded=False
_SHARDED_PROBE_CACHE: dict = {}  # bounded compiled kernels for lockstep ShardedCarriedBands probe projection
_SHARDED_STAGE_BYTES = 256 << 20  # max H2D strip / chunk transfer in project_probes_sharded (<= 512 MiB PJRT)


@lru_cache(maxsize=64)
def _jit_zeros(mesh, spec: PartitionSpec, shape: tuple[int, ...], dtype_name: str):
    """Cached zero-array allocator with explicit ``NamedSharding(mesh, spec)``."""
    sh = NamedSharding(mesh, spec)
    dt = getattr(jnp, dtype_name)

    def _alloc():
        return jnp.zeros(shape, dt)

    return jax.jit(_alloc, out_shardings=sh)


@lru_cache(maxsize=64)
def _jit_slice_axis0(mesh, spec: PartitionSpec, stop0: int):
    """Cached leading axis-0 slice ``a[:stop0]`` onto ``NamedSharding(mesh, spec)``."""
    sh = NamedSharding(mesh, spec)
    n0 = int(stop0)

    def _slice0(a):
        return a[:n0]

    return jax.jit(_slice0, out_shardings=sh)


@lru_cache(maxsize=64)
def _jit_slice_axis1(mesh, spec: PartitionSpec, p0: int, p1: int):
    """Cached axis-1 slice ``x[:, p0:p1]`` onto ``NamedSharding(mesh, spec)``."""
    sh = NamedSharding(mesh, spec)
    s0, s1 = int(p0), int(p1)

    def _slice1(x):
        return x[:, s0:s1]

    return jax.jit(_slice1, out_shardings=sh)


@lru_cache(maxsize=64)
def _jit_slice_4d_k_b(mesh, spec: PartitionSpec, k_stop: int | None, b0: int | None, b1: int | None,
                      kpad: int = 0):
    """Cached 4D slice ``a[:k_stop, b0:b1]`` with optional trailing axis-0 pad ``kpad``."""
    sh = NamedSharding(mesh, spec)
    ks = None if k_stop is None else int(k_stop)
    s0 = None if b0 is None else int(b0)
    s1 = None if b1 is None else int(b1)
    kp = int(kpad)

    def _slice_pad(a):
        sub = a[:ks, s0:s1] if (s0 is not None or s1 is not None) else a[:ks]
        return sub if kp == 0 else jnp.pad(sub, ((0, kp), (0, 0), (0, 0), (0, 0)))

    return jax.jit(_slice_pad, out_shardings=sh)


def release_probe_caches() -> None:
    """Release all module-level probe projection GPU caches and compiled kernels."""
    _KERNEL.clear()
    _PROBE_C_CACHE.clear()
    _PROBE_TBL_CACHE.clear()
    _SLICE_Q_CACHE.clear()
    _SHARDED_PROBE_CACHE.clear()
    for fn in (_jit_zeros, _jit_slice_axis0, _jit_slice_axis1, _jit_slice_4d_k_b):
        fn.cache_clear()


def _blocks(nl: int, nq: int, ns: int, m_r: int, n_p: int, *,
            block_bytes: float | None = None, batch_bytes: float | None = None):
    """``(lb, nlb, pb, nbt)``: left bands per block and blocks, probes per batch and batches.

    The left window is cut into ``nlb`` blocks of ``lb`` bands so that the boxes of one block for every q of a k
    (``2 nq lb ns m_r`` complex numbers: the box and its inverse transform) stay within ``block_bytes``
    (default ``_BLOCK_BYTES``); a probe batch of ``pb`` probes against one block stays within ``batch_bytes``
    (default ``_BATCH_BYTES``).  A window that fits is one block, and the arithmetic is then the same as without blocks.
    """
    b_bytes = _BLOCK_BYTES if block_bytes is None else block_bytes
    p_bytes = _BATCH_BYTES if batch_bytes is None else batch_bytes
    per_band = 2 * nq * ns * m_r * 16
    lb = int(min(nl, max(1, b_bytes // per_band)))
    nlb = -(-nl // lb)
    lb = -(-nl // nlb)                                   # equal blocks, the last padded by at most nlb - 1 bands
    batch = max(1, int(p_bytes // (lb * ns * m_r * 16)))
    nbt = -(-n_p // min(batch, n_p))
    pb = -(-n_p // nbt)
    return lb, nlb, pb, nbt


def draw_probes(sqrt_v, *, n_random: int, n_det: int, seed: int) -> np.ndarray:
    """Probe amplitudes ``xi (n_q, n_det + n_random, n_g) complex128``, deterministic probes first.

    ``sqrt_v (n_q, n_g) float64`` is ``sqrt(v_q(G))`` on the pair sphere (bohr; 0 on dead slots).  Deterministic
    probe ``j`` of a q is the unit vector on its ``j``-th largest ``v_q(G)`` (the head at q = 0), carried exactly
    instead of sampled; the random probes have independent unit-modulus phases ``/ sqrt(n_random)`` on every other
    G.  Host numpy, same on every rank.  For ``n_random >= 1``: ``sum_p |xi[q, p, G]|^2 == v_q(G)`` exactly.
    """
    sqrt_v = np.asarray(sqrt_v, dtype=np.float64)
    n_q, n_g = sqrt_v.shape
    top = np.argsort(-sqrt_v, axis=1, kind="stable")[:, :n_det]
    rng = np.random.default_rng(int(seed) + _STREAM)
    xi = np.zeros((n_q, n_det + n_random, n_g), dtype=np.complex128)
    if n_random:
        xi[:, n_det:] = np.exp(2j * np.pi * rng.random((n_q, n_random, n_g))) / np.sqrt(n_random)
    for j in range(n_q):
        xi[j][:, top[j]] = 0.0
        xi[j, np.arange(n_det), top[j]] = 1.0
    return xi * sqrt_v[:, None, :]


# ── index tables (host, small) ───────────────────────────────────────────────────────────────────────────────────────
def _axis_supports(g_int: np.ndarray, mask: np.ndarray | None, grid) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tight sorted per-axis FFT-box supports ``(s0, s1, s2)`` (always containing 0 for dead-slot safety)."""
    n = np.asarray(grid, dtype=np.int64)
    pts = np.asarray(g_int, dtype=np.int64)
    pts = pts[np.asarray(mask, dtype=bool)] if mask is not None else pts.reshape(-1, 3)
    sups = []
    for a in range(3):
        vals = np.mod(pts[:, a], n[a]) if pts.size else np.zeros(1, dtype=np.int64)
        sups.append(np.unique(np.concatenate([vals, np.zeros(1, dtype=np.int64)])).astype(np.int32))
    return tuple(sups)


def _flat_compact(g_int: np.ndarray, grid, sups, mask: np.ndarray | None = None,
                  *, dead_value: int = 0) -> np.ndarray:
    """Map signed Miller ``(..., 3)`` into compact C-order box ``(len(s0), len(s1), len(s2))``."""
    n = np.asarray(grid, dtype=np.int64)
    g = np.asarray(g_int, dtype=np.int64)
    s0, s1, s2 = sups
    k1, k2 = len(s1), len(s2)
    i0 = np.searchsorted(s0, np.mod(g[..., 0], n[0]))
    i1 = np.searchsorted(s1, np.mod(g[..., 1], n[1]))
    i2 = np.searchsorted(s2, np.mod(g[..., 2], n[2]))
    flat = ((i0 * k1 + i1) * k2 + i2).astype(np.int32)
    return np.where(np.asarray(mask, dtype=bool), flat, np.int32(dead_value)) if mask is not None else flat


def _probe_sphere_plans(grid, w_sups, l_sups, r_sups, mesh):
    """Build canonical ``SphereBoxPlan`` + pruned FFT plans for ``(probe, left, right)``."""
    splan_w = SphereBoxPlan.from_supports(grid, *w_sups)
    splan_l = SphereBoxPlan.from_supports(grid, *l_sups)
    splan_r = SphereBoxPlan.from_supports(grid, *r_sups)
    return (
        splan_w, splan_l,
        splan_w.plan_to_rbox(norm="backward", mesh=mesh),
        splan_l.plan_to_rbox(norm="backward", mesh=mesh),
        splan_r.plan_to_gsphere(norm="backward", mesh=mesh),
    )


def _umklapp(kpts, qpts, kq):
    """``kinv[j, kp]`` = the k with ``kq[j, k] = kp`` and ``g0[j, kp] = k + q_j - k_kp`` (integers): ``(n_q, n_k)``,
    ``(n_q, n_k, 3)``.  ``kpts`` are exact grid nodes, so ``g0`` is an integer to rounding."""
    kinv = k_minus_q(kq)
    kpts = np.asarray(kpts, np.float64)
    d = kpts[kinv] + np.asarray(qpts, np.float64)[:, None, :] - kpts[None, :, :]
    g0 = np.rint(d)
    if np.abs(d - g0).max() > 1e-9:
        raise ValueError(f"GATE refine_kq_table: got k + q - k[kq] off the integers by {np.abs(d - g0).max():.1e}; "
                         "want a reciprocal lattice vector for every (q, k); why: the umklapp of the projection is an "
                         "integer shift of the sphere; fix: pass the exact grid nodes as kpts and qpts.")
    return kinv.astype(np.int32), g0.astype(np.int64)


def _alias_free_box(miller, live, probe_miller, kinv, g0, fft_grid):
    """Smallest FFT-friendly box on which ``F[w_p * u_l](G_r - g0)`` is algebraically alias-free (``~3h + |g0| + 1``)."""
    miller = np.asarray(miller, np.int64)
    big = np.iinfo(np.int64).max
    lo = np.where(live[..., None], miller, big).min(axis=1)
    hi = np.where(live[..., None], miller, -big).max(axis=1)
    p_lo, p_hi = np.min(probe_miller, axis=0), np.max(probe_miller, axis=0)
    need = np.maximum(p_hi - p_lo + 1, (hi - lo + 1).max(axis=0))
    for j in range(len(kinv)):
        lo_l, hi_l = lo[kinv[j]], hi[kinv[j]]
        pos_max = (p_hi[None, :] + hi_l - lo + g0[j]).max(axis=0)
        neg_max = (hi - g0[j] - lo_l - p_lo[None, :]).max(axis=0)
        need = np.maximum(need, np.maximum(pos_max, neg_max) + 1)
    return tuple(int(min(int(n), _smooth_box(int(x)))) for n, x in zip(fft_grid, need))


# ── 1-slot cached device psi (zero WFN re-reads!) ────────────────────────────────────────────────────────────────────
def _get_probe_c_dev(problem, mesh, kps_d, nk: int, nk_pad: int, left, right, n_band: int, n_s: int, n_g_sph: int,
                     budget: int, dev_cr: bool, hoist_ul: bool, dev_cl: bool):
    """1-slot cached device ``(cr_arg, cl_arg)`` reusing ``_RESIDENT``/``_RESIDENT_K``."""
    read_psi_G = problem.read_psi_G
    axes = tuple(mesh.axis_names)
    n_dev = int(mesh.devices.size)
    (l0, l1), (r0, r1) = left, right
    nl, nb = l1 - l0, r1 - r0
    key = (id(read_psi_G), mesh, int(nk), int(nk_pad), left, right, bool(dev_cr), bool(hoist_ul), bool(dev_cl))
    hit = _PROBE_C_CACHE.get(key)
    if hit is not None and hit[0] is read_psi_G:
        return hit[1]

    sh_spec = PartitionSpec(axes)
    rep_spec = PartitionSpec()
    rep = NamedSharding(mesh, rep_spec)
    dummy = device_put_process_local(np.zeros((1,), dtype=np.complex128), rep)

    psi_rep = _resident_psi_cached(problem, mesh)
    psi_k = _resident_k_psi_cached(problem, mesh, nk_pad) if (psi_rep is None and n_dev > 1) else None
    if dev_cr and psi_rep is None and psi_k is None:
        psi_shard_bytes = (nk_pad // n_dev) * n_band * n_s * n_g_sph * 16
        if psi_shard_bytes <= int(_CR_DEV_HBM_FRACTION * budget):
            if n_dev > 1:
                psi_k = _resident_k_sharded(problem, mesh, nk_pad)[0][0]
            else:
                psi_rep = _resident(problem, mesh)[0][0]

    kpad = nk_pad - nk
    if dev_cr:
        if psi_k is not None:
            cr_arg = (psi_k if (r0 == 0 and r1 == n_band)
                      else _jit_slice_4d_k_b(mesh, sh_spec, None, r0, r1)(psi_k))
        elif psi_rep is not None:
            if kpad == 0:
                cr_arg = (psi_rep if (n_dev == 1 and r0 == 0 and r1 == n_band)
                          else _jit_slice_4d_k_b(mesh, sh_spec, None, r0, r1)(psi_rep))
            else:
                cr_arg = _jit_slice_4d_k_b(mesh, sh_spec, None, r0, r1, kpad=kpad)(psi_rep)
        else:
            sds_r = jax.ShapeDtypeStruct((nb, n_s, n_g_sph), jnp.complex128)
            zero_r = np.zeros((nb, n_s, n_g_sph), dtype=np.complex128)
            fetch_r = lambda kp: zero_r if int(kp) >= nk else np.asarray(read_psi_G(int(kp))[r0:r1], np.complex128)
            cr_arg = jax.jit(shard_map(
                lambda k_loc: lax.map(lambda kp: io_callback(fetch_r, sds_r, kp, ordered=False), k_loc),
                mesh=mesh, in_specs=(sh_spec,), out_specs=sh_spec, check_vma=False,
            ))(kps_d)
    else:
        cr_arg = dummy

    if hoist_ul and n_dev > 1:
        if dev_cr and r0 <= l0 and l1 <= r1:
            cl_arg = (cr_arg if (l0 == r0 and l1 == r1)
                      else _jit_slice_4d_k_b(mesh, sh_spec, None, l0 - r0, l1 - r0)(cr_arg))
        elif psi_k is not None:
            cl_arg = (psi_k if (l0 == 0 and l1 == n_band)
                      else _jit_slice_4d_k_b(mesh, sh_spec, None, l0, l1)(psi_k))
        elif psi_rep is not None:
            if kpad == 0:
                cl_arg = _jit_slice_4d_k_b(mesh, sh_spec, None, l0, l1)(psi_rep)
            else:
                cl_arg = _jit_slice_4d_k_b(mesh, sh_spec, None, l0, l1, kpad=kpad)(psi_rep)
        else:
            sds_l = jax.ShapeDtypeStruct((nl, n_s, n_g_sph), jnp.complex128)
            zero_l = np.zeros((nl, n_s, n_g_sph), dtype=np.complex128)
            fetch_l = lambda k: zero_l if int(k) >= nk else np.asarray(read_psi_G(int(k))[l0:l1], np.complex128)
            cl_arg = jax.jit(shard_map(
                lambda k_loc: lax.map(lambda k: io_callback(fetch_l, sds_l, k, ordered=False), k_loc),
                mesh=mesh, in_specs=(sh_spec,), out_specs=sh_spec, check_vma=False,
            ))(kps_d)
    elif dev_cl:
        if psi_rep is not None:
            cl_arg = (psi_rep if (l0 == 0 and l1 == n_band)
                      else _jit_slice_4d_k_b(mesh, rep_spec, None, l0, l1)(psi_rep))
        elif psi_k is not None:
            cl_arg = _jit_slice_4d_k_b(mesh, rep_spec, nk, l0, l1)(psi_k)
        else:
            sds_l = jax.ShapeDtypeStruct((nl, n_s, n_g_sph), jnp.complex128)
            fetch_l = lambda k: np.asarray(read_psi_G(int(k))[l0:l1], np.complex128)
            ks_l = device_put_process_local(np.arange(nk, dtype=np.int32), rep)
            cl_arg = jax.jit(shard_map(
                lambda k_all: lax.map(lambda k: io_callback(fetch_l, sds_l, k, ordered=False), k_all),
                mesh=mesh, in_specs=(rep_spec,), out_specs=rep_spec, check_vma=False,
            ))(ks_l)
    else:
        cl_arg = dummy

    _PROBE_C_CACHE.clear()                                          # 1-slot cache: release prior mesh immediately
    _PROBE_C_CACHE[key] = (read_psi_G, (cr_arg, cl_arg))
    return cr_arg, cl_arg


def _get_probe_tables_dev(problem, qpts, probe_miller, fft_grid, mesh, nk: int, nk_pad: int, nq: int, nq_pad: int,
                          left, right, n_s: int, n_g_sph: int, budget: int, *, n_v: int = 1):
    """1-slot cached alias-free box, compact Fourier supports, and kp index tables."""
    refs = (problem.miller, problem.live, problem.kpts, problem.kq, qpts, probe_miller)
    axes = tuple(mesh.axis_names)
    n_dev = int(mesh.devices.size)
    key = tuple(id(r) for r in refs) + (
        tuple(int(x) for x in fft_grid), mesh, int(nk_pad), int(nq), int(nq_pad), left, right, int(n_v))
    hit = _PROBE_TBL_CACHE.get(key)
    if hit is not None and all(a is b for a, b in zip(hit[0], refs)):
        return hit[1]

    miller = np.asarray(problem.miller)
    live = np.asarray(problem.live, bool)
    pm = np.asarray(probe_miller, np.int64)
    kinv, g0 = _umklapp(problem.kpts, qpts, problem.kq)
    grid = _alias_free_box(miller, live, pm, kinv, g0, fft_grid)
    ar_g = miller[None] - g0[:, :, None, :]                         # (nq, nk, n_G, 3)
    ar_mask = np.broadcast_to(live[None], (nq, nk, n_g_sph))
    r_sups = _axis_supports(ar_g, ar_mask, grid)
    m_r = int(np.prod(grid))
    nl, nb = left[1] - left[0], right[1] - right[0]

    cr_shard_bytes = (nk_pad // n_dev) * nb * n_s * n_g_sph * 16
    dev_cr = cr_shard_bytes <= int(_CR_DEV_HBM_FRACTION * budget)
    cl_bytes = nk * nl * n_s * n_g_sph * 16
    dev_cl = cl_bytes <= int(_CL_DEV_HBM_FRACTION * budget)
    ul_bytes = nk * nl * n_s * m_r * 16
    hoist_ul = dev_cl and (ul_bytes <= int(_UL_HOIST_HBM_FRACTION * budget))

    w_sups = _axis_supports(pm, None, grid)
    i_s = _flat_compact(pm, grid, w_sups)
    l_sups = _axis_supports(miller, live, grid)
    ml_box = int(len(l_sups[0]) * len(l_sups[1]) * len(l_sups[2]))
    a_l = _flat_compact(miller, grid, l_sups, mask=live, dead_value=ml_box)
    a_r = np.transpose(_flat_compact(ar_g, grid, r_sups, mask=ar_mask), (1, 0, 2))  # (nk, nq, n_G)

    kps = np.arange(nk_pad, dtype=np.int32)                         # canonical [0..nk_pad): matches k_cache 100%
    kps_safe = np.minimum(kps, nk - 1)                              # in-bounds index for host metadata tables
    nq_tot = int(n_v) * int(nq)
    kq_tiled = np.tile(np.asarray(problem.kq, np.int32), (int(n_v), 1))
    q_pad_idx = np.concatenate([np.arange(nq_tot, dtype=np.int32), np.zeros(nq_pad - nq_tot, dtype=np.int32)])
    kq_pad = kq_tiled[q_pad_idx]                                    # (nq_pad, nk)

    sh = NamedSharding(mesh, PartitionSpec(axes))
    rep = NamedSharding(mesh, PartitionSpec())
    put_sh = lambda a: device_put_process_local(np.ascontiguousarray(a), sh)
    put_rep = lambda a: device_put_process_local(np.ascontiguousarray(a), rep)
    il_rep = put_rep(a_l)
    il_sh = put_sh(a_l[kps_safe]) if (dev_cl and n_dev > 1) else il_rep

    entry = (
        grid, dev_cr, dev_cl, hoist_ul, (w_sups, l_sups, r_sups),
        put_sh(kps), put_sh(kinv.T[kps_safe]), put_sh(a_r[kps_safe]),
        put_sh(kq_pad), put_rep(i_s), il_sh, il_rep,
    )
    _PROBE_TBL_CACHE.clear()                                        # 1-slot cache: bound HBM
    _PROBE_TBL_CACHE[key] = (refs, entry)
    return entry


# ── the sharded mesh program ─────────────────────────────────────────────────────────────────────────────────────────
def _kernel(read_psi_G, mesh, grid, shapes, left, right, nq: int, nq_pad: int, nbt: int, pb: int, n_p: int,
            lb: int, nlb: int, hoist_w: bool, hoist_ul: bool, dev_cr: bool, dev_cl: bool,
            hoist_ul_blk: bool = False, supports=None, vertices: tuple[int, ...] = (0,)):
    """Jitted ``shard_map`` computing ``c_pad (nq_pad, n_p, nk, L, B)`` sharded ``by_q`` via ``lax.all_to_all``."""
    from .face_grid import _apply_vertex_right

    verts = tuple(int(v) for v in vertices)
    n_v = len(verts)
    multi_v = (verts != (0,))
    nq_tot = n_v * int(nq)
    n_k, _, ns, ng = shapes
    (l0, l1), (r0, r1) = left, right
    nl, nb = l1 - l0, r1 - r0
    nb_v = n_v * nb
    nl_pad = lb * nlb
    axes = tuple(mesh.axis_names)
    n_dev = int(mesh.devices.size)
    n1, n2, n3 = grid
    m_r = n1 * n2 * n3
    if supports is None:
        full_s = tuple(np.arange(d, dtype=np.int32) for d in grid)
        w_sups = l_sups = r_sups = full_s
    else:
        w_sups, l_sups, r_sups = supports
    sup_key = tuple(tuple(a.tobytes() for a in s) for s in (w_sups, l_sups, r_sups))
    key = (id(read_psi_G), mesh, tuple(grid), tuple(shapes), tuple(left), tuple(right),
           int(nq), int(nq_pad), int(nbt), int(pb), int(n_p), int(lb), int(nlb),
           bool(hoist_w), bool(hoist_ul), bool(dev_cr), bool(dev_cl), bool(hoist_ul_blk),
           sup_key, verts)
    hit = _KERNEL.get(key)
    if hit is not None and hit[0] is read_psi_G:
        return hit[1]
    _KERNEL.clear()

    r_sh = tuple(int(len(a)) for a in r_sups)
    mr_out = int(np.prod(r_sh))
    splan_w, splan_l, plan_w, plan_ul, plan_r = _probe_sphere_plans(grid, w_sups, l_sups, r_sups, mesh)

    need_io_r = not dev_cr
    need_io_l = (not hoist_ul) and (not hoist_ul_blk) and (not dev_cl)
    sds_r = jax.ShapeDtypeStruct((nb, ns, ng), jnp.complex128) if need_io_r else None
    sds_l1 = jax.ShapeDtypeStruct((nl, ns, ng), jnp.complex128) if need_io_l else None
    zero_r = np.zeros((nb, ns, ng), dtype=np.complex128) if need_io_r else None
    fetch_r = (
        (lambda kp: zero_r if int(kp) >= n_k else np.asarray(read_psi_G(int(kp))[r0:r1], np.complex128))
        if need_io_r else None
    )
    fetch_l1 = (lambda k: np.asarray(read_psi_G(int(k))[l0:l1], np.complex128)) if need_io_l else None

    def _run_body(kps, kinv, i_r, kq_loc, xi, i_s, i_l, cr_arg, cl_arg):
        # 1. Hoist probe IFFTs w(q, ..., pb, n1, n2, n3) ONCE outside work loops
        if hoist_w:
            if nbt == 1:
                def _make_w_q1(xi_q):
                    return plan_w(splan_w.scatter_to_compact(xi_q, i_s, compact_index=True))

                w_all = lax.map(_make_w_q1, xi[:, 0])               # (nq, pb, n1, n2, n3)
            else:
                def _make_w_q(xi_q):
                    def _make_w_b(xi_b):
                        return plan_w(splan_w.scatter_to_compact(xi_b, i_s, compact_index=True))

                    return lax.map(_make_w_b, xi_q)

                w_all = lax.map(_make_w_q, xi)                      # (nq, nbt, pb, n1, n2, n3)
        else:
            w_all = None

        def _eval_u(u_blk, n_blk: int, ir_j, q_probe, crc):
            if hoist_w:
                def one_batch_w(w_b):
                    f = plan_r(w_b[:, None, None] * u_blk[None]).reshape(pb * n_blk, ns, mr_out)
                    t_g = jnp.take(f, ir_j, axis=-1, mode="clip").reshape(pb * n_blk, ns * ng)
                    out = lax.dot_general(t_g, crc, (((1,), (1,)), ((), ())))
                    return (m_r * out).reshape(pb, n_blk, nb_v)

                if nbt == 1:
                    return one_batch_w(q_probe)[None]
                return lax.map(one_batch_w, q_probe)

            def one_batch(xi_jb):
                w = plan_w(splan_w.scatter_to_compact(xi_jb, i_s, compact_index=True))
                f = plan_r(w[:, None, None] * u_blk[None]).reshape(pb * n_blk, ns, mr_out)
                t_g = jnp.take(f, ir_j, axis=-1, mode="clip").reshape(pb * n_blk, ns * ng)
                out = lax.dot_general(t_g, crc, (((1,), (1,)), ((), ())))
                return (m_r * out).reshape(pb, n_blk, nb_v)

            if nbt == 1:
                return one_batch(q_probe[0])[None]
            return lax.map(one_batch, q_probe)

        def _fetch_cr_step(a):
            if dev_cr:
                kp, ks, ir, cr = a
            else:
                kp, ks, ir = a
                cr = io_callback(fetch_r, sds_r, kp, ordered=False)
            crc3 = jnp.conj(cr)
            if not multi_v:
                return ks, ir, crc3.reshape(nb, ns * ng)
            crc_v = jnp.concatenate(
                [_apply_vertex_right(crc3, v, axis=1, conjugate=True).reshape(nb, ns * ng) for v in verts],
                axis=0,
            )
            return ks, ir, crc_v

        probe_all = w_all if hoist_w else xi
        kp_in = (kps, kinv, i_r, cr_arg) if dev_cr else (kps, kinv, i_r)

        if hoist_ul_blk:
            # 2a. Hoist left-window IFFTs one block at a time OUTSIDE (kp, q):
            cl_pad = (jnp.pad(cl_arg, ((0, 0), (0, nl_pad - nl), (0, 0), (0, 0)))
                      if nl_pad > nl else cl_arg)

            def one_blk(b):
                cl_b = lax.dynamic_slice_in_dim(cl_pad, b * lb, lb, axis=1)

                def _make_ub_k(ka):
                    cb_k, il_k = ka
                    return plan_ul(splan_l.scatter_to_compact(cb_k, il_k, compact_index=True))

                if n_dev > 1:
                    ub_loc = lax.map(_make_ub_k, (cl_b, i_l))
                    u_b_all = lax.all_gather(ub_loc, axes, axis=0, tiled=True)[:n_k]
                else:
                    u_b_all = lax.map(_make_ub_k, (cl_b[:n_k], i_l[:n_k]))

                def one_kp_blk(a):
                    ks, ir, crc = _fetch_cr_step(a)

                    def one_q_blk(q_args):
                        k_l, ir_j, q_probe = q_args
                        return _eval_u(u_b_all[k_l], lb, ir_j, q_probe, crc)

                    return lax.map(one_q_blk, (ks, ir, probe_all))

                out_b = lax.map(one_kp_blk, kp_in)                  # (nk_loc, nq, nbt, pb, lb, nb_v)
                nk_loc = out_b.shape[0]
                return out_b.reshape(nk_loc, nq, nbt * pb, lb, nb_v)[:, :, :n_p]

            out_blks = lax.map(one_blk, jnp.arange(nlb, dtype=jnp.int32))  # (nlb, nk_loc, nq, n_p, lb, nb_v)
            nk_loc = out_blks.shape[1]
            out_loc = jnp.moveaxis(out_blks, 0, 3).reshape(nk_loc, nq, n_p, nl_pad, nb_v)[:, :, :, :nl]
        else:
            # 2b. Hoist full left-window IFFTs u_l(k_l, L, ns, n1, n2, n3) ONCE across all q, or stream
            if hoist_ul:
                def _make_ul_k(ka):
                    cl_k, il_k = ka
                    return plan_ul(splan_l.scatter_to_compact(cl_k, il_k, compact_index=True))

                if n_dev > 1:
                    ul_loc = lax.map(_make_ul_k, (cl_arg, i_l))
                    u_l_all = lax.all_gather(ul_loc, axes, axis=0, tiled=True)[:n_k]
                else:
                    u_l_all = lax.map(_make_ul_k, (cl_arg[:n_k], i_l[:n_k]))
            else:
                u_l_all = None

            def one_kp(a):
                ks, ir, crc = _fetch_cr_step(a)

                def one_q(q_args):
                    k_l, ir_j, q_probe = q_args
                    if hoist_ul:
                        return _eval_u(u_l_all[k_l], nl, ir_j, q_probe, crc)

                    cl = cl_arg[k_l] if dev_cl else io_callback(fetch_l1, sds_l1, k_l, ordered=False)
                    il_k = i_l[k_l]

                    if nlb == 1:
                        return _eval_u(
                            plan_ul(splan_l.scatter_to_compact(cl, il_k, compact_index=True)),
                            nl, ir_j, q_probe, crc,
                        )

                    if nl_pad > nl:
                        cl = jnp.pad(cl, ((0, nl_pad - nl), (0, 0), (0, 0)))

                    def one_block(cb):
                        return _eval_u(
                            plan_ul(splan_l.scatter_to_compact(cb, il_k, compact_index=True)),
                            lb, ir_j, q_probe, crc,
                        )

                    o = lax.map(one_block, cl.reshape(nlb, lb, ns, ng))
                    return jnp.moveaxis(o, 0, 2).reshape(nbt, pb, nl_pad, nb_v)[:, :, :nl]

                return lax.map(one_q, (ks, ir, probe_all))

            out_loc = lax.map(one_kp, kp_in)                        # (nk_loc, nq, nbt, pb, L, nb_v)
            nk_loc = out_loc.shape[0]
            out_loc = out_loc.reshape(nk_loc, nq, nbt * pb, nl, nb_v)[:, :, :n_p]

        if multi_v:
            out_loc = (
                out_loc.reshape(out_loc.shape[0], nq, n_p, nl, n_v, nb)
                .transpose(0, 4, 1, 2, 3, 5)
                .reshape(out_loc.shape[0], nq_tot, n_p, nl, nb)
            )

        # 3. Pad q axis to nq_pad right before all_to_all (zero wasted FFTs/GEMMs on dummy q slots)
        if nq_pad > nq_tot:
            out_loc = jnp.pad(out_loc, ((0, 0), (0, nq_pad - nq_tot), (0, 0), (0, 0), (0, 0)))
        if n_dev > 1:
            by_q_loc = lax.all_to_all(out_loc, axes, split_axis=1, concat_axis=0, tiled=True)
        else:
            by_q_loc = out_loc
        by_q_k = by_q_loc[:n_k]                                     # (n_k, nq_loc, n_p, L, B)
        return jax.vmap(lambda q_i, kq_q: jnp.transpose(by_q_k[kq_q, q_i], (1, 0, 2, 3)))(
            jnp.arange(kq_loc.shape[0], dtype=jnp.int32), kq_loc)

    sh, rep = PartitionSpec(axes), PartitionSpec()
    shard_cl = (hoist_ul or hoist_ul_blk) and n_dev > 1
    il_spec = sh if shard_cl else rep
    cr_spec = sh if dev_cr else rep
    cl_spec = sh if shard_cl else rep
    base_specs = (sh, sh, sh, sh, rep, rep, il_spec, cr_spec, cl_spec)

    f = jax.jit(shard_map(
        _run_body, mesh=mesh, in_specs=base_specs, out_specs=sh, check_vma=False))
    _KERNEL[key] = (read_psi_G, f)
    return f


def _trs_g_gather_map(miller_src: np.ndarray, live_src: np.ndarray, k_src: np.ndarray,
                      miller_dst: np.ndarray, live_dst: np.ndarray, k_dst: np.ndarray
                      ) -> tuple[np.ndarray, np.ndarray, bool]:
    """Gather table ``(src_idx (ng,) int32, valid_dst (ng,) bool, is_bijection)`` for G-space TRS ``T``."""
    lv0 = np.asarray(live_src, dtype=bool)
    lvc = np.asarray(live_dst, dtype=bool)
    ng = int(lvc.shape[0])
    g0 = np.asarray(miller_src, dtype=np.int64)[lv0]
    gc = np.asarray(miller_dst, dtype=np.int64)[lvc]
    g_shift = np.rint(np.asarray(k_src, dtype=np.float64) + np.asarray(k_dst, dtype=np.float64)).astype(np.int64)
    gp = -g0 - g_shift[None, :]
    if len(g0) > 0 and len(gc) > 0 and max(int(np.max(np.abs(gc))), int(np.max(np.abs(gp)))) < int(_G_PACK_OFF):
        c_keys = _pack_g_int64(gc)
        c_ord = np.argsort(c_keys)
        c_sorted = c_keys[c_ord]
        gp_keys = _pack_g_int64(gp)
        pos = np.searchsorted(c_sorted, gp_keys, side="right") - 1
        in_b = pos >= 0
        safe_pos = np.where(in_b, pos, 0)
        hit = in_b & (c_sorted[safe_pos] == gp_keys)
        dst = np.where(hit, c_ord[safe_pos], -1)
    else:
        gmap = {(int(r[0]), int(r[1]), int(r[2])): j for j, r in enumerate(gc)}
        dst = np.array([gmap.get((int(r[0]), int(r[1]), int(r[2])), -1) for r in gp], dtype=np.int64)
    src_idx = np.zeros(ng, dtype=np.int32)
    valid_dst = np.zeros(ng, dtype=bool)
    valid = dst >= 0
    lv0_pos = np.flatnonzero(lv0)
    lvc_pos = np.flatnonzero(lvc)
    dst_pos = lvc_pos[dst[valid]]
    src_idx[dst_pos] = lv0_pos[valid].astype(np.int32)
    valid_dst[dst_pos] = True
    is_bij = (int(valid_dst.sum()) == int(lv0.sum())) and (int(lv0.sum()) == int(lvc.sum()))
    return src_idx, valid_dst, bool(is_bij)


def _plan_sharded_probe_batches(
    nl: int,
    nr: int,
    n_p: int,
    n_s: int,
    m_r: int,
    ng_pad: int,
    ng_p: int,
    n_dev: int,
    budget: float,
    n_v: int = 1,
) -> tuple[int, int, int, int]:
    """Return ``(lb_loc, pb, nbt, xi_stage_p)`` for :func:`project_probes_sharded`.

    Scales FFT grid & ``all_to_all`` buffers directly with live ``budget`` (no hardcoded
    512 MiB / 2 GiB caps on 80 GB GPUs) and decouples compute probe batching ``pb`` from
    the ``<= 256 MiB`` PJRT H2D ``xi`` staging strip ``xi_stage_p``.
    """
    bud = max(1.0, float(budget))
    grid_budget = int(0.08 * bud)
    fft_budget = int(0.12 * bud)
    tg_budget = min(2 << 30, int(0.06 * bud))
    c_budget = min(1 << 30, int(0.03 * bud))
    nr_eff = int(nr) * max(1, int(n_v))

    target_pb = min(int(n_p), 8)
    lb_by_grid = max(1, int(grid_budget // max(1, int(n_s) * int(m_r) * 16)))
    lb_by_g = max(1, int(tg_budget // max(1, int(n_s) * int(ng_pad) * 16)))
    lb_by_c = max(1, int(c_budget // max(1, int(n_dev) * nr_eff * 16)))
    while target_pb > 4 and int(fft_budget // max(1, target_pb * int(n_s) * int(m_r) * 16)) < 4:
        target_pb = max(4, target_pb // 2)
    lb_for_pb = max(1, int(fft_budget // max(1, target_pb * int(n_s) * int(m_r) * 16)))
    lb_loc = max(1, min(-(-int(nl) // max(1, int(n_dev))), lb_by_grid, lb_by_g, lb_by_c, lb_for_pb))
    lb_tot = lb_loc * max(1, int(n_dev))

    pb_by_tg = max(1, int(tg_budget // max(1, lb_loc * int(n_s) * int(ng_pad) * 16)))
    pb_by_fft = max(1, int(fft_budget // max(1, lb_loc * int(n_s) * int(m_r) * 16)))
    pb_by_c = max(1, int(c_budget // max(1, lb_tot * nr_eff * 16)))
    pb_cap = max(1, min(int(n_p), pb_by_tg, pb_by_fft, pb_by_c))
    nbt = -(-int(n_p) // pb_cap)
    pb = -(-int(n_p) // nbt)
    xi_stage_p = max(1, min(pb, int((256 << 20) // max(1, int(ng_p) * 16))))
    return lb_loc, pb, nbt, xi_stage_p


def _sharded_probe_kernels(mesh, grid, supports, ns: int, ng: int, ng_pad: int, lb_loc: int, pb: int, nbt: int,
                           n_p: int, nr: int, xi_stage_p: int | None = None,
                           vertices: tuple[int, ...] = (0,)):
    """Compiled constant-shape lockstep ``shard_map`` kernels for G-sharded :func:`project_probes_sharded`.

    ``crc_loc`` stays sharded along ``G`` ``(nr, ns, ng_loc)`` (same HBM as row-sharding) so ``t_g`` crosses
    devices via ``lax.all_to_all`` (``1/P`` of ``all_gather`` NCCL volume!), followed by a local GEMM
    ``(pb * lb_tot, ns * ng_loc) @ (nr, ns * ng_loc)^T`` and a tiny ``ordered_psum`` over ``(pb, lb_tot, nr)``.
    """
    from .face_grid import _apply_vertex_right

    verts = tuple(int(v) for v in vertices)
    n_v = len(verts)
    multi_v = (verts != (0,))
    xi_p = int(pb) if xi_stage_p is None else int(xi_stage_p)
    w_sups, l_sups, r_sups = supports
    sup_key = tuple(tuple(a.tobytes() for a in s) for s in (w_sups, l_sups, r_sups))
    key = ("sharded_probe_g", mesh, tuple(int(x) for x in grid), sup_key, int(ns), int(ng), int(ng_pad),
           int(lb_loc), int(pb), int(nbt), int(n_p), int(nr), int(xi_p), verts)
    hit = _SHARDED_PROBE_CACHE.get(key)
    if hit is not None:
        return hit
    if len(_SHARDED_PROBE_CACHE) >= 64:
        _SHARDED_PROBE_CACHE.clear()

    axes = tuple(mesh.axis_names)
    n_dev = int(mesh.devices.size)
    ng_loc = int(ng_pad) // n_dev
    lb_tot = int(lb_loc) * n_dev
    m_r = int(np.prod(grid))
    r_sh = tuple(int(len(a)) for a in r_sups)
    mr_out = int(np.prod(r_sh))
    splan_w, splan_l, plan_w, plan_ul, plan_r = _probe_sphere_plans(grid, w_sups, l_sups, r_sups, mesh)

    sh_sp = PartitionSpec(axes)
    g_sp = PartitionSpec(None, None, axes)
    rep_sp = PartitionSpec()

    def _make_w_batch(xb, i_s):
        # xb: (xi_p, ng_p) -> w_b: (xi_p, n1, n2, n3)
        return plan_w(splan_w.scatter_to_compact(xb, i_s, compact_index=True))

    def _make_ul(cl_loc, il_k):
        # cl_loc: (lb_loc, ns, ng) -> u_l: (lb_loc, ns, n1, n2, n3)
        return plan_ul(splan_l.scatter_to_compact(cl_loc, il_k, compact_index=True))

    def _project_one_q(u_l, w_q, ir_j, crc_loc):
        # u_l: (lb_loc, ns, n1, n2, n3) [sharded by lb], w_q: (nbt, pb, n1, n2, n3) [rep],
        # ir_j: (ng,) [rep], crc_loc: (nr, ns, ng_loc) [sharded by G]
        # -> returns (n_p, lb_tot, nr) [charge] or (n_v, n_p, lb_tot, nr) [multi-vertex] replicated!
        if not multi_v:
            crc_mat = crc_loc.reshape(nr, ns * ng_loc)
        else:
            crc_mat = jnp.concatenate(
                [_apply_vertex_right(crc_loc, v, axis=1, conjugate=True).reshape(nr, ns * ng_loc) for v in verts],
                axis=0,
            )

        def one_b(w_b):
            f = plan_r(w_b[:, None, None] * u_l[None]).reshape(pb * lb_loc, ns, mr_out)
            t_g_loc = jnp.take(f, ir_j, axis=2, mode="clip").reshape(pb, lb_loc, ns, ng)
            t_g_pad = (jnp.pad(t_g_loc, ((0, 0), (0, 0), (0, 0), (0, ng_pad - ng)))
                       if ng_pad > ng else t_g_loc)
            t_g_sh = (lax.all_to_all(t_g_pad, axes, split_axis=3, concat_axis=1, tiled=True)
                      if n_dev > 1 else t_g_pad)
            c_part = m_r * lax.dot_general(
                t_g_sh.reshape(pb * lb_tot, ns * ng_loc),
                crc_mat,
                (((1,), (1,)), ((), ())),
            ).reshape(pb, lb_tot, n_v * nr)
            return ordered_psum(c_part, axes) if n_dev > 1 else c_part

        out = lax.map(one_b, w_q) if nbt > 1 else one_b(w_q[0])[None]
        out = out.reshape(nbt * pb, lb_tot, n_v * nr)[:n_p]
        if not multi_v:
            return out
        return out.reshape(n_p, lb_tot, n_v, nr).transpose(2, 0, 1, 3)

    fns = (
        jax.jit(shard_map(_make_w_batch, mesh=mesh, in_specs=(rep_sp, rep_sp), out_specs=rep_sp, check_vma=False)),
        jax.jit(shard_map(_make_ul, mesh=mesh, in_specs=(sh_sp, rep_sp), out_specs=sh_sp, check_vma=False)),
        jax.jit(shard_map(_project_one_q, mesh=mesh, in_specs=(sh_sp, rep_sp, rep_sp, g_sp),
                          out_specs=rep_sp, check_vma=False)),
    )
    _SHARDED_PROBE_CACHE[key] = fns
    return fns


def _crc_zeros_g_mesh(mesh, nr: int, ns: int, ng_pad: int):
    """Allocate zero-initialized G-sharded ``crc (nr, ns, ng_pad)`` at ``P(None, None, axes)``."""
    key = ("crc_zeros_g", mesh, int(nr), int(ns), int(ng_pad))
    hit = _SHARDED_PROBE_CACHE.get(key)
    if hit is None:
        if len(_SHARDED_PROBE_CACHE) >= 64:
            _SHARDED_PROBE_CACHE.clear()
        g_spec = PartitionSpec(None, None, tuple(mesh.axis_names))
        shape = (int(nr), int(ns), int(ng_pad))
        hit = _jit_zeros(mesh, g_spec, shape, "complex128")
        _SHARDED_PROBE_CACHE[key] = hit
    return hit()


def _crc_scatter_g_mesh(mesh, ns: int, ng: int, ng_pad: int, is_conj: bool):
    """GPU-direct ``row-owner -> G-shard`` staging for ``crc (nr, ns, ng_pad)`` via ``lax.all_to_all``."""
    key = ("crc_scatter_g", mesh, int(ns), int(ng), int(ng_pad), bool(is_conj))
    hit = _SHARDED_PROBE_CACHE.get(key)
    if hit is not None:
        return hit
    if len(_SHARDED_PROBE_CACHE) >= 64:
        _SHARDED_PROBE_CACHE.clear()
    axes = tuple(mesh.axis_names)
    n_dev = int(mesh.devices.size)
    g_sp = PartitionSpec(None, None, axes)
    dev_sp = PartitionSpec(axes)
    rep_sp = PartitionSpec()
    ns_i, ng_i, ngp_i = int(ns), int(ng), int(ng_pad)

    def _scatter_local(crc_loc, buf_loc, all_j_idx, all_valid, g_idx, g_valid):
        # buf_loc: (1, r_ch, ns, ng) owned by this device -> transform on GPU -> all_to_all to G-shard -> scatter
        raw = buf_loc[0]
        if is_conj:
            g = jnp.take(raw, g_idx, axis=2, mode="clip")
            if ns_i == 2:
                g = jnp.stack([g[:, 1, :], -g[:, 0, :]], axis=1)
            elif ns_i == 4:
                g = jnp.stack([g[:, 1, :], -g[:, 0, :], g[:, 3, :], -g[:, 2, :]], axis=1)
            val = jnp.where(g_valid[None, None, :], g, jnp.zeros_like(g))
        else:
            val = jnp.where(g_valid[None, None, :], jnp.conj(raw), jnp.zeros_like(raw))
        val_pad = jnp.pad(val, ((0, 0), (0, 0), (0, ngp_i - ng_i))) if ngp_i > ng_i else val
        g_part = (lax.all_to_all(val_pad, axes, split_axis=2, concat_axis=0, tiled=True)
                  if n_dev > 1 else val_pad)
        g_masked = jnp.where(all_valid[:, None, None], g_part, jnp.zeros_like(g_part))
        return crc_loc.at[all_j_idx].add(g_masked)

    fn = jax.jit(
        shard_map(
            _scatter_local, mesh=mesh,
            in_specs=(g_sp, dev_sp, rep_sp, rep_sp, rep_sp, rep_sp),
            out_specs=g_sp, check_vma=False,
        ),
        donate_argnums=(0,),
    )
    _SHARDED_PROBE_CACHE[key] = fn
    return fn


def _cl_stage_strip_mesh(mesh):
    """GPU-direct ``ordered_psum_scatter`` moving owned left bands ``(n_dev, lb_tot, ns, g_len)`` -> ``P(axes)``."""
    key = ("cl_stage_strip", mesh)
    hit = _SHARDED_PROBE_CACHE.get(key)
    if hit is not None:
        return hit
    if len(_SHARDED_PROBE_CACHE) >= 64:
        _SHARDED_PROBE_CACHE.clear()
    axes = tuple(mesh.axis_names)
    n_dev = int(mesh.devices.size)
    dev_sp = PartitionSpec(axes)

    def _scatter_cl_local(send_loc):
        slab = send_loc[0]
        return ordered_psum_scatter(slab, axes, scatter_dimension=0, tiled=True) if n_dev > 1 else slab

    fn = jax.jit(shard_map(_scatter_cl_local, mesh=mesh, in_specs=(dev_sp,), out_specs=dev_sp, check_vma=False))
    _SHARDED_PROBE_CACHE[key] = fn
    return fn


def _cl_trs_mask_mesh(mesh, ns: int, is_conj: bool):
    """Apply GPU-direct G-space TRS ``T`` (when ``is_conj``) and live-sphere mask to ``cl (lb_tot, ns, ng)``."""
    key = ("cl_trs_mask", mesh, int(ns), bool(is_conj))
    hit = _SHARDED_PROBE_CACHE.get(key)
    if hit is not None:
        return hit
    if len(_SHARDED_PROBE_CACHE) >= 64:
        _SHARDED_PROBE_CACHE.clear()
    axes = tuple(mesh.axis_names)
    sh_sp = PartitionSpec(axes)
    rep_sp = PartitionSpec()
    ns_i = int(ns)

    def _mask_local(cl_loc, g_idx, g_valid):
        if is_conj:
            g = jnp.take(cl_loc, g_idx, axis=2, mode="clip")
            t = jnp.conj(g)
            if ns_i == 2:
                t = jnp.stack([t[:, 1, :], -t[:, 0, :]], axis=1)
            elif ns_i == 4:
                t = jnp.stack([t[:, 1, :], -t[:, 0, :], t[:, 3, :], -t[:, 2, :]], axis=1)
            return jnp.where(g_valid[None, None, :], t, jnp.zeros_like(t))
        return jnp.where(g_valid[None, None, :], cl_loc, jnp.zeros_like(cl_loc))

    fn = jax.jit(
        shard_map(_mask_local, mesh=mesh, in_specs=(sh_sp, rep_sp, rep_sp), out_specs=sh_sp, check_vma=False),
        donate_argnums=(0,),
    )
    _SHARDED_PROBE_CACHE[key] = fn
    return fn


def _apply_trs_occ_pair_mesh(mesh):
    """In-place GPU transpose copy ``c[q, p, k_dst, ov_m, n] = c[q, p, k_src, l_of_r[n], r_of_ov[m]]`` on ``by_q``."""
    key = ("trs_occ_pair_mesh", mesh)
    hit = _SHARDED_PROBE_CACHE.get(key)
    if hit is not None:
        return hit
    if len(_SHARDED_PROBE_CACHE) >= 64:
        _SHARDED_PROBE_CACHE.clear()
    axes = tuple(mesh.axis_names)
    by_q = PartitionSpec(axes)
    rep_sp = PartitionSpec()

    def _copy_pair_local(c_loc, q_idx, k_src, k_dst, ov_m, l_of_r, r_of_ov):
        nq_loc = c_loc.shape[0]
        rank = jnp.int32(0)
        for ax in axes:
            rank = rank * jnp.int32(int(mesh.shape[ax])) + lax.axis_index(ax)
        q0 = rank * nq_loc
        is_owner = (q_idx >= q0) & (q_idx < q0 + nq_loc)
        z0 = jnp.int32(0)
        qi = jnp.where(is_owner, q_idx - q0, z0)
        q_sl = lax.dynamic_index_in_dim(c_loc, qi, axis=0, keepdims=False)       # (n_p, n_k, nl, nr)
        src_k = lax.dynamic_index_in_dim(q_sl, k_src, axis=1, keepdims=False)    # (n_p, nl, nr)
        cur_dst = lax.dynamic_index_in_dim(q_sl, k_dst, axis=1, keepdims=False)  # (n_p, nl, nr)
        t1 = jnp.take(src_k, l_of_r, axis=1)                                     # (n_p, nr, nr)
        t2 = jnp.take(t1, r_of_ov, axis=2)                                       # (n_p, nr, n_ov)
        blk = jnp.swapaxes(t2, 1, 2)                                             # (n_p, n_ov, nr)
        new_dst = cur_dst.at[:, ov_m, :].set(blk)
        upd = jnp.where(is_owner, new_dst, cur_dst)[None, :, None, :, :]
        return lax.dynamic_update_slice(c_loc, upd, (qi, z0, k_dst, z0, z0))

    fn = jax.jit(
        shard_map(
            _copy_pair_local, mesh=mesh,
            in_specs=(by_q, rep_sp, rep_sp, rep_sp, rep_sp, rep_sp, rep_sp),
            out_specs=by_q, check_vma=False,
        ),
        donate_argnums=(0,),
    )
    _SHARDED_PROBE_CACHE[key] = fn
    return fn


def split_probe_couplings(c_both, n_first: int, mesh, *, keep_padded: bool = False, consume: bool = True):
    """Split fused couplings ``(nq_eff, n_a + n_b, nk, nl, nr)`` into ``(c_a, c_b)`` on device (zero host bounce).

    When ``consume=True`` (default), deletes ``c_both`` after slicing to reclaim HBM immediately.
    """
    n_a = int(n_first)
    if not isinstance(c_both, jax.Array):
        arr = np.asarray(c_both)
        return np.ascontiguousarray(arr[:, :n_a]), np.ascontiguousarray(arr[:, n_a:])
    n_dev = int(mesh.devices.size)
    axes = tuple(mesh.axis_names)
    n_tot_p = int(c_both.shape[1])
    n_b = n_tot_p - n_a
    n_k = int(c_both.shape[2])
    sh = getattr(c_both, "sharding", None)
    spec = getattr(sh, "spec", None)
    sharded_on_q = isinstance(sh, NamedSharding) and spec is not None and len(spec) >= 1 and spec[0] is not None

    def _out_spec(np_slice: int):
        if keep_padded or sharded_on_q:
            return spec if sharded_on_q else PartitionSpec(axes)
        if n_dev > 1 and n_k % n_dev == 0:
            return PartitionSpec(None, None, axes)
        if n_dev > 1 and np_slice % n_dev == 0:
            return PartitionSpec(None, axes)
        return PartitionSpec()

    def _slice_p(arr, p0: int, p1: int, out_sp):
        skey = ("split_p", mesh, int(p0), int(p1), out_sp)
        fn = _SHARDED_PROBE_CACHE.get(skey)
        if fn is None:
            if len(_SHARDED_PROBE_CACHE) >= 64:
                _SHARDED_PROBE_CACHE.clear()
            fn = _jit_slice_axis1(mesh, out_sp, p0, p1)
            _SHARDED_PROBE_CACHE[skey] = fn
        return fn(arr)

    c_a = _slice_p(c_both, 0, n_a, _out_spec(n_a))
    c_b = _slice_p(c_both, n_a, n_tot_p, _out_spec(n_b))
    if consume and c_a is not c_both and c_b is not c_both and not c_both.is_deleted():
        c_both.delete()
    return c_a, c_b


def _update_c_q_mesh(mesh):
    """Lockstep donated ``shard_map`` slice update into ``c_pad (nq_pad, n_p, n_k, nl, nr)`` sharded ``P(axes, ...)``.

    Every rank enters this jit in lockstep with identical shapes (zero cross-rank compile-agreement
    deadlock and zero D2H/H2D bounce of ``c_blk``).  Compiles ONCE per mesh regardless of tail or overlap
    ``m_real`` widths by slicing a fixed-width ``w = min(c_blk.shape[1], nl)`` window clamped to
    ``[0, nl - w]`` and masking positions outside ``[m0, m0 + m_real)`` via runtime ``m_real_idx``.
    """
    key = ("upd_c_q_mesh", mesh)
    hit = _SHARDED_PROBE_CACHE.get(key)
    if hit is not None:
        return hit
    if len(_SHARDED_PROBE_CACHE) >= 64:
        _SHARDED_PROBE_CACHE.clear()
    axes = tuple(mesh.axis_names)
    by_q = PartitionSpec(axes)
    rep_sp = PartitionSpec()

    def _refine_update_c_q_mesh(c_loc, c_blk, q_idx, k_idx, m0_idx, m_real_idx):
        nq_loc = c_loc.shape[0]
        nl_tot = int(c_loc.shape[3])
        lb_w = int(c_blk.shape[1])
        w = min(lb_w, nl_tot)
        rank = jnp.int32(0)
        for ax in axes:
            rank = rank * jnp.int32(int(mesh.shape[ax])) + lax.axis_index(ax)
        q0 = rank * nq_loc
        is_owner = (q_idx >= q0) & (q_idx < q0 + nq_loc)
        z0 = jnp.int32(0)
        qi = jnp.where(is_owner, q_idx - q0, z0)
        start = jnp.minimum(m0_idx, jnp.int32(nl_tot - w))
        shift = m0_idx - start
        pos = jnp.arange(w, dtype=jnp.int32)
        src_idx = jnp.clip(pos - shift, 0, lb_w - 1)
        blk_shifted = jnp.take(c_blk, src_idx, axis=1)[None, :, None, :, :]
        valid = (pos >= shift) & (pos < shift + m_real_idx)
        cur = lax.dynamic_slice(c_loc, (qi, z0, k_idx, start, z0), (1, c_blk.shape[0], 1, w, c_blk.shape[2]))
        upd = jnp.where(is_owner & valid[None, None, None, :, None], blk_shifted, cur)
        return lax.dynamic_update_slice(c_loc, upd, (qi, z0, k_idx, start, z0))

    fn = jax.jit(
        shard_map(
            _refine_update_c_q_mesh, mesh=mesh,
            in_specs=(by_q, rep_sp, rep_sp, rep_sp, rep_sp, rep_sp),
            out_specs=by_q, check_vma=False,
        ),
        donate_argnums=(0,),
    )
    _SHARDED_PROBE_CACHE[key] = fn
    return fn


def _update_c_qv_mesh(mesh):
    """Lockstep donated ``shard_map`` multi-vertex slice update into ``c_pad`` (zero ``c_blk[vi]`` slices).

    Writes all ``n_v`` vertex slots ``vi * nq + q`` from ``c_blk (n_v, n_p, lb_tot, nr)`` in one
    fused ``lax.scan`` pass, compiling once per ``(mesh, shape)`` with zero intermediate allocations.
    """
    key = ("upd_c_qv_mesh", mesh)
    hit = _SHARDED_PROBE_CACHE.get(key)
    if hit is not None:
        return hit
    if len(_SHARDED_PROBE_CACHE) >= 64:
        _SHARDED_PROBE_CACHE.clear()
    axes = tuple(mesh.axis_names)
    by_q = PartitionSpec(axes)
    rep_sp = PartitionSpec()

    def _refine_update_c_qv_mesh(c_loc, c_blk, q_idx, nq_idx, k_idx, m0_idx, m_real_idx):
        nq_loc = c_loc.shape[0]
        nl_tot = int(c_loc.shape[3])
        n_v_i = int(c_blk.shape[0])
        lb_w = int(c_blk.shape[2])
        w = min(lb_w, nl_tot)
        rank = jnp.int32(0)
        for ax in axes:
            rank = rank * jnp.int32(int(mesh.shape[ax])) + lax.axis_index(ax)
        q0 = rank * nq_loc
        z0 = jnp.int32(0)
        start = jnp.minimum(m0_idx, jnp.int32(nl_tot - w))
        shift = m0_idx - start
        pos = jnp.arange(w, dtype=jnp.int32)
        src_idx = jnp.clip(pos - shift, 0, lb_w - 1)
        valid = (pos >= shift) & (pos < shift + m_real_idx)

        def one_v(carry_c, args):
            vi, c_v = args
            qv_idx = vi * nq_idx + q_idx
            is_owner = (qv_idx >= q0) & (qv_idx < q0 + nq_loc)
            qi = jnp.where(is_owner, qv_idx - q0, z0)
            blk_shifted = jnp.take(c_v, src_idx, axis=1)[None, :, None, :, :]
            cur = lax.dynamic_slice(carry_c, (qi, z0, k_idx, start, z0), (1, c_v.shape[0], 1, w, c_v.shape[2]))
            upd = jnp.where(is_owner & valid[None, None, None, :, None], blk_shifted, cur)
            return lax.dynamic_update_slice(carry_c, upd, (qi, z0, k_idx, start, z0)), None

        c_out, _ = lax.scan(one_v, c_loc, (jnp.arange(n_v_i, dtype=jnp.int32), c_blk))
        return c_out

    fn = jax.jit(
        shard_map(
            _refine_update_c_qv_mesh, mesh=mesh,
            in_specs=(by_q, rep_sp, rep_sp, rep_sp, rep_sp, rep_sp, rep_sp),
            out_specs=by_q, check_vma=False,
        ),
        donate_argnums=(0,),
    )
    _SHARDED_PROBE_CACHE[key] = fn
    return fn


def _zeros_c_pad_mesh(mesh, shape_c: tuple[int, int, int, int, int]):
    """Lockstep allocation of zero-initialized ``c_pad`` sharded ``P(axes, ...)``."""
    key = ("zeros_c_pad_mesh", mesh, shape_c)
    hit = _SHARDED_PROBE_CACHE.get(key)
    if hit is None:
        if len(_SHARDED_PROBE_CACHE) >= 64:
            _SHARDED_PROBE_CACHE.clear()
        sh_by_ax = NamedSharding(mesh, PartitionSpec(tuple(mesh.axis_names)))

        def _refine_alloc_c_pad():
            return jnp.zeros(shape_c, dtype=jnp.complex128)

        hit = jax.jit(_refine_alloc_c_pad, out_shardings=sh_by_ax)
        _SHARDED_PROBE_CACHE[key] = hit
    return hit()


def _trim_c_pad(c_pad, nq: int, nq_pad: int, n_k: int, n_p: int, mesh, *, keep_padded: bool):
    """Trim ``c_pad`` along axis 0 when ``not keep_padded`` and ``nq_pad != nq``."""
    if nq_pad == nq or keep_padded:
        return c_pad
    n_dev = int(mesh.devices.size)
    axes = tuple(mesh.axis_names)
    if n_dev > 1 and n_k % n_dev == 0:
        out_spec = PartitionSpec(None, None, axes)
    elif n_dev > 1 and n_p % n_dev == 0:
        out_spec = PartitionSpec(None, axes)
    else:
        out_spec = PartitionSpec()
    slice_key = (mesh, int(nq), out_spec)
    if slice_key not in _SLICE_Q_CACHE:
        if len(_SLICE_Q_CACHE) >= 8:
            _SLICE_Q_CACHE.clear()
        _SLICE_Q_CACHE[slice_key] = _jit_slice_axis0(mesh, out_spec, nq)
    c_out = _SLICE_Q_CACHE[slice_key](c_pad)
    c_pad.delete()
    return c_out


def project_probes_sharded(problem, qpts, probe_miller, xi, *, fft_grid, mesh, keep_padded: bool = False,
                           card_bytes: float | None = None, vertices: tuple[int, ...] = (0,)):
    """Lockstep, zero-``io_callback``, G-sharded ``all_to_all`` probe projection for :class:`ShardedCarriedBands`.

    * Right bands ``crc`` stay G-sharded ``(nr, ns, ng_loc)`` (same HBM as row-sharding) so ``t_g`` crosses
      devices via ``lax.all_to_all`` (``1 / P`` of ``all_gather`` NCCL volume), unblocking multi-probe
      batching ``pb`` up to ``8`` and eliminating ``gather_rows_lockstep`` host bounces via GPU-direct staging;
    * Exact spinless TRS symmetry (``ns == 1``, non-TRIM ``(k, kp)`` pairs with ``right ⊆ left``) skips
      redundant partner ``(q, -k-q)`` FFTs/GEMMs on overlapping blocks and fills them on GPU via exact transpose;
    * All H2D transfers stay strictly ``<= 256 MiB``; output is assembled in-place in ``by_q`` sharding.
    """
    from jax.sharding import SingleDeviceSharding

    verts = tuple(int(v) for v in vertices)
    if not verts or any(v < 0 or v > 3 for v in verts):
        raise ValueError(f"project_probes_sharded: vertices must be nonempty with entries in 0..3; got {verts}")
    n_v = len(verts)
    multi_v = (verts != (0,))
    carrier = problem.read_psi_G.sharded_carrier
    carried, row_off, _, slot_of_k, is_conj_of_k, k_par_of_k = carrier
    left = tuple(int(a) for a in problem.left)
    right = tuple(int(a) for a in problem.right)
    (l0, l1), (r0, r1) = left, right
    nl, nr = l1 - l0, r1 - r0
    n_dev = int(mesh.devices.size)
    axes = tuple(mesh.axis_names)
    from .refine_face import card_bytes as agreed_card_bytes
    budget = float(agreed_card_bytes(mesh, card_bytes))

    miller = np.asarray(problem.miller)
    live = np.asarray(problem.live, bool)
    kpts = np.asarray(problem.kpts, dtype=np.float64)
    kq = np.asarray(problem.kq, dtype=np.int32)
    pm = np.asarray(probe_miller, np.int64)
    n_k, n_g_sph = live.shape
    nq, n_p, ng_p = xi.shape
    n_s = int(carried.n_s)
    if multi_v and n_s != 4:
        raise ValueError(
            f"project_probes_sharded: non-scalar vertices {verts} require 4-spinor wavefunctions (n_s=4); "
            f"got n_s={n_s}"
        )
    nq_tot = n_v * nq
    nq_pad = -(-nq_tot // n_dev) * n_dev
    shape_c = (nq_pad, n_p, n_k, nl, nr)
    if nl == 0 or nr == 0 or nq == 0 or n_p == 0:
        return _trim_c_pad(_zeros_c_pad_mesh(mesh, shape_c), nq_tot, nq_pad, n_k, n_p, mesh, keep_padded=keep_padded)

    kinv, g0 = _umklapp(kpts, qpts, kq)
    grid = _alias_free_box(miller, live, pm, kinv, g0, fft_grid)
    ar_g = miller[None] - g0[:, :, None, :]
    ar_mask = np.broadcast_to(live[None], (nq, n_k, n_g_sph))
    w_sups = _axis_supports(pm, None, grid)
    l_sups = _axis_supports(miller, live, grid)
    r_sups = _axis_supports(ar_g, ar_mask, grid)
    i_s_h = _flat_compact(pm, grid, w_sups)
    ml_box = int(len(l_sups[0]) * len(l_sups[1]) * len(l_sups[2]))
    a_l_h = _flat_compact(miller, grid, l_sups, mask=live, dead_value=ml_box)          # (nk, n_G)
    a_r_h = _flat_compact(ar_g, grid, r_sups, mask=ar_mask)         # (nq, nk, n_G)
    m_r = int(np.prod(grid))

    ng_pad = -(-n_g_sph // n_dev) * n_dev
    ng_loc = ng_pad // n_dev
    # Size (lb_loc, pb) from live device budget; decouple compute pb from <= 256 MiB xi H2D staging.
    lb_loc, pb, nbt, xi_stage_p = _plan_sharded_probe_batches(
        nl, nr, n_p, n_s, m_r, ng_pad, ng_p, n_dev, budget, n_v=n_v,
    )
    lb_tot = lb_loc * n_dev

    make_w_fn, make_ul_fn, proj_q_fn = _sharded_probe_kernels(
        mesh, grid, (w_sups, l_sups, r_sups), n_s, n_g_sph, ng_pad, lb_loc, pb, nbt, n_p, nr,
        xi_stage_p=xi_stage_p, vertices=verts)

    sh_by_ax = NamedSharding(mesh, PartitionSpec(axes))
    rep = NamedSharding(mesh, PartitionSpec())
    i_s_d = device_put_process_local(np.ascontiguousarray(i_s_h), rep)
    n_tot_p = nbt * pb
    n_xi_strips = -(-n_tot_p // xi_stage_p)
    xi_flat = np.zeros((nq, n_xi_strips * xi_stage_p, ng_p), dtype=np.complex128)
    xi_flat[:, :n_p] = xi
    xi_strips = xi_flat.reshape(nq, n_xi_strips, xi_stage_p, ng_p)

    def _stage_make_w_q(q_idx: int):
        """Stage ``xi_strips[q_idx]`` H2D in ``<= 256 MiB`` strips independent of compute batching ``pb``."""
        parts = []
        try:
            for st in range(n_xi_strips):
                xb_d = device_put_process_local(np.ascontiguousarray(xi_strips[q_idx, st]), rep)
                try:
                    parts.append(make_w_fn(xb_d, i_s_d))
                finally:
                    xb_d.delete()
            if len(parts) == 1 and xi_stage_p == pb and nbt == 1:
                w_out = parts[0][None]
                if w_out is not parts[0] and not parts[0].is_deleted():
                    parts[0].delete()
                return w_out
            if xi_stage_p == pb:
                w_out = jnp.stack(parts, axis=0)
            else:
                w_cat = parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=0)
                w_out = w_cat[:n_tot_p].reshape((nbt, pb) + tuple(int(g) for g in grid))
                if w_cat is not w_out and w_cat is not parts[0] and not w_cat.is_deleted():
                    w_cat.delete()
            for _p in parts:
                if _p is not w_out and not _p.is_deleted():
                    _p.delete()
            return w_out
        except Exception:
            for _p in parts:
                if not _p.is_deleted():
                    _p.delete()
            raise

    # Hoist all w_q on GPU if total <= 0.18 * budget, else build per q
    hoist_w_all = (nq * nbt * pb * m_r * 16) <= int(0.18 * budget)
    w_q_list = []
    if hoist_w_all:
        for q in range(nq):
            w_q_list.append(_stage_make_w_q(q))

    # Precompute GPU TRS gather tables per conjugate k once (small int32/bool arrays)
    trs_g_maps: dict[int, tuple[np.ndarray, np.ndarray, bool]] = {}
    for ki in range(n_k):
        if bool(is_conj_of_k[ki]):
            k_par = int(k_par_of_k[ki])
            trs_g_maps[ki] = _trs_g_gather_map(
                miller[k_par], live[k_par], kpts[k_par], miller[ki], live[ki], kpts[ki])
    dummy_g_idx_d = device_put_process_local(np.zeros(n_g_sph, dtype=np.int32), rep)

    # Exact spinless TRS Occ x Occ pairing: c[q, p, -k-q, m, n] = c[q, p, k, n, m] for non-TRIM (k, kp) pairs
    trs_partner: dict[tuple[int, int], int] = {}
    r_of_l = np.full(nl, -1, dtype=np.int64)
    l_of_r = np.full(nr, -1, dtype=np.int64)
    if n_s == 1 and n_k > 1 and np.any(is_conj_of_k):
        rm = carried.row_map
        rs = carried.row_scale
        phys_l = np.arange(row_off + l0, row_off + l1, dtype=np.int64) if rm is None else rm[row_off + l0:row_off + l1]
        sc_l = np.ones(nl, dtype=np.float64) if rs is None else rs[row_off + l0:row_off + l1]
        phys_r = np.arange(row_off + r0, row_off + r1, dtype=np.int64) if rm is None else rm[row_off + r0:row_off + r1]
        sc_r = np.ones(nr, dtype=np.float64) if rs is None else rs[row_off + r0:row_off + r1]
        r_pos_by_phys = {int(phys_r[n]): n for n in range(nr) if sc_r[n] == 1.0}
        l_pos_by_phys = {int(phys_l[m]): m for m in range(nl) if sc_l[m] == 1.0}
        for m in range(nl):
            if sc_l[m] == 1.0 and int(phys_l[m]) in r_pos_by_phys:
                r_of_l[m] = r_pos_by_phys[int(phys_l[m])]
        for n in range(nr):
            if sc_r[n] == 1.0 and int(phys_r[n]) in l_pos_by_phys:
                l_of_r[n] = l_pos_by_phys[int(phys_r[n])]
        if np.all(l_of_r >= 0) and np.any(r_of_l >= 0):
            k_minus = np.full(n_k, -1, dtype=np.int64)
            ok_km = True
            for i in range(n_k):
                diff = kpts + kpts[i][None, :]
                dist = np.max(np.abs(diff - np.rint(diff)), axis=1)
                j = int(np.argmin(dist))
                if dist[j] > 1e-6:
                    ok_km = False
                    break
                k_minus[i] = j
            if ok_km:
                k_trs_ok = np.zeros(n_k, dtype=bool)
                for i in range(n_k):
                    jm = int(k_minus[i])
                    if jm == i:
                        continue
                    if int(slot_of_k[i]) == int(slot_of_k[jm]) and (bool(is_conj_of_k[i]) != bool(is_conj_of_k[jm])):
                        k_conj, k_orig = (i, jm) if bool(is_conj_of_k[i]) else (jm, i)
                        if (int(k_par_of_k[k_conj]) == k_orig
                                and k_conj in trs_g_maps and trs_g_maps[k_conj][2]):
                            k_trs_ok[i] = True
                for q in range(nq):
                    seen_k: set[int] = set()
                    for k_i in range(n_k):
                        if k_i in seen_k:
                            continue
                        kp_i = int(kq[q, k_i])
                        k_part = int(k_minus[kp_i])
                        if (k_part != k_i and k_part not in seen_k
                                and k_trs_ok[k_i] and k_trs_ok[kp_i]
                                and int(kq[q, k_part]) == int(k_minus[k_i])):
                            seen_k.add(k_i)
                            seen_k.add(k_part)
                            # Prefer computing non-conjugate k_i so skipped blocks concentrate on conj k
                            if bool(is_conj_of_k[k_i]) and not bool(is_conj_of_k[k_part]):
                                k_src, k_dst = k_part, k_i
                            else:
                                k_src, k_dst = k_i, k_part
                            trs_partner[(q, k_dst)] = k_src

    # Precompute deterministic per-device physical-row ownership maps (identical on all ranks)
    flat_devs = list(mesh.devices.flat)
    local_devs = [(i, d) for i, d in enumerate(flat_devs) if d.process_index == jax.process_index()]
    ord_to_di = {oi: di for di, oi in enumerate(carried.local_ords)}
    rpd = int(carried.rows_per_dev)
    rm = carried.row_map
    rs = carried.row_scale

    right_by_dev: list[list[tuple[int, int, float]]] = [[] for _ in range(n_dev)]
    for j in range(nr):
        log_r = row_off + r0 + j
        phys_r = int(rm[log_r]) if rm is not None else log_r
        sc_r = float(rs[log_r]) if rs is not None else 1.0
        owner = phys_r // rpd
        right_by_dev[owner].append((j, phys_r - owner * rpd, sc_r))
    m_max_r = max((len(v) for v in right_by_dev), default=0)
    r_ch = max(1, min(m_max_r, int(_SHARDED_STAGE_BYTES // max(1, n_s * ng_pad * 16)))) if m_max_r > 0 else 1

    def _stage_crc_kp(kp: int):
        sl_kp = int(slot_of_k[kp])
        is_c = bool(is_conj_of_k[kp])
        crc_d = _crc_zeros_g_mesh(mesh, nr, n_s, ng_pad)
        scatter_fn = _crc_scatter_g_mesh(mesh, n_s, n_g_sph, ng_pad, is_c)
        if is_c:
            g_idx_h, g_val_h, _ = trs_g_maps[kp]
            g_idx_d = device_put_process_local(np.ascontiguousarray(g_idx_h), rep)
            g_val_d = device_put_process_local(np.ascontiguousarray(g_val_h), rep)
        else:
            g_idx_d = dummy_g_idx_d
            g_val_d = device_put_process_local(np.ascontiguousarray(live[kp]), rep)
        k_data = carried.local_data[sl_kp]
        for c0 in range(0, m_max_r, r_ch):
            all_j = np.zeros(n_dev * r_ch, dtype=np.int32)
            all_v = np.zeros(n_dev * r_ch, dtype=bool)
            for d in range(n_dev):
                sl_d = right_by_dev[d][c0:c0 + r_ch]
                for t_i, (j_dst, _, _) in enumerate(sl_d):
                    all_j[d * r_ch + t_i] = j_dst
                    all_v[d * r_ch + t_i] = True
            shards = []
            for oi, dev in local_devs:
                di = ord_to_di[oi]
                buf = np.zeros((1, r_ch, n_s, n_g_sph), dtype=np.complex128)
                sl_o = right_by_dev[oi][c0:c0 + r_ch]
                for t_i, (_, loc_r, sc_r) in enumerate(sl_o):
                    row_v = k_data[di * rpd + loc_r]
                    buf[0, t_i] = row_v * sc_r if sc_r != 1.0 else row_v
                sh_d = device_put_process_local(buf, SingleDeviceSharding(dev))
                jax.block_until_ready(sh_d)
                shards.append(sh_d)
            buf_arr = jax.make_array_from_single_device_arrays((n_dev, r_ch, n_s, n_g_sph), sh_by_ax, shards)
            del shards
            j_d = device_put_process_local(all_j, rep)
            v_d = device_put_process_local(all_v, rep)
            crc_d = scatter_fn(crc_d, buf_arr, j_d, v_d, g_idx_d, g_val_d)
            buf_arr.delete()
            j_d.delete()
            v_d.delete()
        if is_c:
            g_idx_d.delete()
        g_val_d.delete()
        return crc_d

    hoist_cr_all = (n_k * nr * n_s * ng_loc * 16) <= int(0.20 * budget)
    cr_all = [_stage_crc_kp(kp) for kp in range(n_k)] if hoist_cr_all else None

    # Pre-allocate output directly in by_q sharding (nq_pad, n_p, n_k, nl, nr) in lockstep across all ranks!
    c_pad = _zeros_c_pad_mesh(mesh, shape_c)

    cl_strip_fn = _cl_stage_strip_mesh(mesh)
    g_step_cl = max(1, min(n_g_sph, int(_SHARDED_STAGE_BYTES // max(1, lb_tot * n_s * 16))))

    def _stage_cl_block(k_l: int, m0: int, m1: int):
        sl_kl = int(slot_of_k[k_l])
        is_c = bool(is_conj_of_k[k_l])
        m_real = m1 - m0
        k_data = carried.local_data[sl_kl]
        # Build per-local-device ownership list for [m0, m1)
        loc_entries: dict[int, list[tuple[int, int, float]]] = {oi: [] for oi, _ in local_devs}
        for j in range(m_real):
            log_r = row_off + l0 + m0 + j
            phys_r = int(rm[log_r]) if rm is not None else log_r
            owner = phys_r // rpd
            if owner in loc_entries:
                sc_l = float(rs[log_r]) if rs is not None else 1.0
                loc_entries[owner].append((j, phys_r - owner * rpd, sc_l))

        if g_step_cl >= n_g_sph:
            shards = []
            for oi, dev in local_devs:
                di = ord_to_di[oi]
                buf = np.zeros((1, lb_tot, n_s, n_g_sph), dtype=np.complex128)
                for j, loc_r, sc_l in loc_entries[oi]:
                    row_v = k_data[di * rpd + loc_r]
                    buf[0, j] = row_v * sc_l if sc_l != 1.0 else row_v
                sh_d = device_put_process_local(buf, SingleDeviceSharding(dev))
                jax.block_until_ready(sh_d)
                shards.append(sh_d)
            send_arr = jax.make_array_from_single_device_arrays((n_dev, lb_tot, n_s, n_g_sph), sh_by_ax, shards)
            del shards
            cl_raw = cl_strip_fn(send_arr)
            send_arr.delete()
        else:
            parts = []
            for g0_s in range(0, n_g_sph, g_step_cl):
                g1_s = min(n_g_sph, g0_s + g_step_cl)
                gw = g1_s - g0_s
                shards = []
                for oi, dev in local_devs:
                    di = ord_to_di[oi]
                    buf = np.zeros((1, lb_tot, n_s, g_step_cl), dtype=np.complex128)
                    for j, loc_r, sc_l in loc_entries[oi]:
                        row_v = k_data[di * rpd + loc_r, :, g0_s:g1_s]
                        buf[0, j, :, :gw] = row_v * sc_l if sc_l != 1.0 else row_v
                    sh_d = device_put_process_local(buf, SingleDeviceSharding(dev))
                    jax.block_until_ready(sh_d)
                    shards.append(sh_d)
                send_arr = jax.make_array_from_single_device_arrays((n_dev, lb_tot, n_s, g_step_cl), sh_by_ax, shards)
                del shards
                p_strip = cl_strip_fn(send_arr)
                send_arr.delete()
                parts.append(p_strip)
            cl_cat = jnp.concatenate(parts, axis=2)
            for _p in parts:
                _p.delete()
            cl_raw = cl_cat[:, :, :n_g_sph] if cl_cat.shape[2] > n_g_sph else cl_cat
            if cl_raw is not cl_cat:
                cl_cat.delete()

        mask_fn = _cl_trs_mask_mesh(mesh, n_s, is_c)
        if is_c:
            g_idx_h, g_val_h, _ = trs_g_maps[k_l]
            g_idx_d = device_put_process_local(np.ascontiguousarray(g_idx_h), rep)
            g_val_d = device_put_process_local(np.ascontiguousarray(g_val_h), rep)
        else:
            g_idx_d = dummy_g_idx_d
            g_val_d = device_put_process_local(np.ascontiguousarray(live[k_l]), rep)
        cl_d = mask_fn(cl_raw, g_idx_d, g_val_d)
        if is_c:
            g_idx_d.delete()
        g_val_d.delete()
        return cl_d

    # Partition [0, nl) into blocks <= lb_tot, aligning boundaries with contiguous Occ-overlap runs so
    # all overlapping Occ rows benefit from exact TRS skipping without splitting into extra blocks.
    m_blocks: list[tuple[int, int, bool]] = []
    ov_m_skipped: list[int] = []
    if trs_partner and np.any(r_of_l >= 0):
        ov_flag = r_of_l >= 0
        runs: list[tuple[int, int, bool]] = []
        r_start = 0
        for i in range(1, nl):
            if bool(ov_flag[i]) != bool(ov_flag[r_start]):
                runs.append((r_start, i, bool(ov_flag[r_start])))
                r_start = i
        runs.append((r_start, nl, bool(ov_flag[r_start])))
        if len(runs) <= 4:
            for a0, a1, is_ov in runs:
                for m0 in range(a0, a1, lb_tot):
                    m1 = min(a1, m0 + lb_tot)
                    m_blocks.append((m0, m1, is_ov))
                    if is_ov:
                        ov_m_skipped.extend(range(m0, m1))
        else:
            for m0 in range(0, nl, lb_tot):
                m1 = min(nl, m0 + lb_tot)
                is_ov = bool(np.all(ov_flag[m0:m1]))
                m_blocks.append((m0, m1, is_ov))
                if is_ov:
                    ov_m_skipped.extend(range(m0, m1))
    else:
        for m0 in range(0, nl, lb_tot):
            m_blocks.append((m0, min(nl, m0 + lb_tot), False))

    upd_fn = _update_c_qv_mesh(mesh) if multi_v else _update_c_q_mesh(mesh)
    nq_d = device_put_process_local_cached(np.int32(nq), rep) if multi_v else None
    if hoist_cr_all:
        # Optimal order: outer k_l (nk iters) -> (m0, m1) -> active q:
        # stages each left band and computes plan_ul ONLY ONCE across active q!
        for k_l in range(n_k):
            il_kd = None
            k_d = device_put_process_local_cached(np.int32(k_l), rep)
            for m0, m1, is_ov in m_blocks:
                m_real = m1 - m0
                q_active = [q for q in range(nq) if not (is_ov and (q, k_l) in trs_partner)]
                if not q_active:
                    continue
                if il_kd is None:
                    il_kd = device_put_process_local(np.ascontiguousarray(a_l_h[k_l]), rep)
                cl_d = _stage_cl_block(k_l, m0, m1)
                u_l = make_ul_fn(cl_d, il_kd)
                cl_d.delete()
                m0_d = device_put_process_local_cached(np.int32(m0), rep)
                m_real_d = device_put_process_local_cached(np.int32(m_real), rep)
                for q in q_active:
                    kp = int(kq[q, k_l])
                    ir_qd = device_put_process_local(np.ascontiguousarray(a_r_h[q, kp]), rep)
                    if hoist_w_all:
                        w_q = w_q_list[q]
                        c_blk = proj_q_fn(u_l, w_q, ir_qd, cr_all[kp])
                    else:
                        w_q = _stage_make_w_q(q)
                        c_blk = proj_q_fn(u_l, w_q, ir_qd, cr_all[kp])
                        w_q.delete()
                    ir_qd.delete()
                    q_d = device_put_process_local_cached(np.int32(q), rep)
                    if multi_v:
                        c_pad = upd_fn(c_pad, c_blk, q_d, nq_d, k_d, m0_d, m_real_d)
                    else:
                        c_pad = upd_fn(c_pad, c_blk, q_d, k_d, m0_d, m_real_d)
                    c_blk.delete()
                u_l.delete()
            if il_kd is not None:
                il_kd.delete()
        for _cr in cr_all:
            _cr.delete()
    else:
        # Streaming fallback when all nk G-sharded crc exceed 20% budget: stream one kp at a time
        for kp in range(n_k):
            crc_kp = None
            for q in range(nq):
                k_l = int(kinv[q, kp])
                active_blks = [(m0, m1) for m0, m1, is_ov in m_blocks
                               if not (is_ov and (q, k_l) in trs_partner)]
                if not active_blks:
                    continue
                if crc_kp is None:
                    crc_kp = _stage_crc_kp(kp)
                il_kd = device_put_process_local(np.ascontiguousarray(a_l_h[k_l]), rep)
                ir_qd = device_put_process_local(np.ascontiguousarray(a_r_h[q, kp]), rep)
                if hoist_w_all:
                    w_q = w_q_list[q]
                else:
                    w_q = _stage_make_w_q(q)
                q_d = device_put_process_local_cached(np.int32(q), rep)
                k_d = device_put_process_local_cached(np.int32(k_l), rep)
                for m0, m1 in active_blks:
                    m_real = m1 - m0
                    cl_d = _stage_cl_block(k_l, m0, m1)
                    u_l = make_ul_fn(cl_d, il_kd)
                    cl_d.delete()
                    c_blk = proj_q_fn(u_l, w_q, ir_qd, crc_kp)
                    u_l.delete()
                    m0_d = device_put_process_local_cached(np.int32(m0), rep)
                    m_real_d = device_put_process_local_cached(np.int32(m_real), rep)
                    if multi_v:
                        c_pad = upd_fn(c_pad, c_blk, q_d, nq_d, k_d, m0_d, m_real_d)
                    else:
                        c_pad = upd_fn(c_pad, c_blk, q_d, k_d, m0_d, m_real_d)
                    c_blk.delete()
                if not hoist_w_all:
                    w_q.delete()
                il_kd.delete()
                ir_qd.delete()
            if crc_kp is not None:
                crc_kp.delete()

    # Fill skipped spinless TRS partner blocks directly on GPU (zero host bounce, exact transpose)
    if trs_partner and ov_m_skipped:
        ov_m_arr = np.ascontiguousarray(ov_m_skipped, dtype=np.int32)
        l_of_r_arr = np.ascontiguousarray(l_of_r, dtype=np.int32)
        r_of_ov_arr = np.ascontiguousarray(r_of_l[ov_m_arr], dtype=np.int32)
        _put_tbl = lambda a: (
            (device_put_process_local_cached(a, rep), False)
            if a.nbytes <= 65536 else (device_put_process_local(a, rep), True)
        )
        l_of_r_d, own_lr = _put_tbl(l_of_r_arr)
        ov_m_d, own_ov = _put_tbl(ov_m_arr)
        r_of_ov_d, own_ro = _put_tbl(r_of_ov_arr)
        copy_fn = _apply_trs_occ_pair_mesh(mesh)
        try:
            for (q, k_dst), k_src in sorted(trs_partner.items()):
                q_d = device_put_process_local_cached(np.int32(q), rep)
                ks_d = device_put_process_local_cached(np.int32(k_src), rep)
                kd_d = device_put_process_local_cached(np.int32(k_dst), rep)
                c_pad = copy_fn(c_pad, q_d, ks_d, kd_d, ov_m_d, l_of_r_d, r_of_ov_d)
        finally:
            if own_lr:
                l_of_r_d.delete()
            if own_ov:
                ov_m_d.delete()
            if own_ro:
                r_of_ov_d.delete()

    dummy_g_idx_d.delete()
    for _w in w_q_list:
        _w.delete()
    i_s_d.delete()

    return _trim_c_pad(c_pad, nq_tot, nq_pad, n_k, n_p, mesh, keep_padded=keep_padded)


def project_probes(problem, qpts, probe_miller, xi, *, fft_grid, mesh, batch=None, keep_padded: bool = False,
                   card_bytes: float | None = None, vertices: tuple[int, ...] = (0,)):
    """Couplings ``c (n_v * n_q, P, n_k, L, B) complex128`` of the probes ``xi (n_q, P, n_g)`` (Eq. 6).

    ``c[q, p, k, m, n] = (1 / N_r) sum_r psi_mk(r) conj(psi_n,k+q(r)) w_p(r)``,
    ``w_p(r) = sum_G xi[q, p, G] exp(2 pi i (q + G) . r)``, evaluated on the exact ``3h + |g0| + 1``
    alias-free box via GWJAX's :class:`common.fourier_plan.LocalFourierPlan` with tight G-sphere supports,
    IBZ-parent ``u_l`` pullback, and zero-WFN-re-read GPU reconstruction from ``_RESIDENT_K`` / ``_IBZ_PSI_CACHE``.
    ``card_bytes``: agreed per-card memory limit across all processes (prevents multi-node compile divergence);
    falls back to :func:`centroid.refine_face.card_bytes` when omitted.
    When ``keep_padded=True``, returns the
    zero-padded ``(nq_pad, P, n_k, L, B)`` array sharded ``by_q`` directly with zero copy or replication.
    Otherwise trims to ``n_v * n_q`` while preserving sharding across ``n_k`` or ``P`` whenever divisible (releasing
    the padded buffer immediately so two copies never coexist in HBM); never gathered to host.
    """
    verts = tuple(int(v) for v in vertices)
    if not verts or any(v < 0 or v > 3 for v in verts):
        raise ValueError(f"project_probes: vertices must be nonempty with entries in 0..3; got {verts}")
    if getattr(problem.read_psi_G, "sharded_carrier", None) is not None:
        return project_probes_sharded(
            problem, qpts, probe_miller, xi, fft_grid=fft_grid, mesh=mesh,
            keep_padded=keep_padded, card_bytes=card_bytes, vertices=verts)
    left = tuple(int(a) for a in problem.left)
    right = tuple(int(a) for a in problem.right)
    n_dev = int(mesh.devices.size)
    from .refine_face import card_bytes as agreed_card_bytes
    budget = float(agreed_card_bytes(mesh, card_bytes))
    n_k, n_g_sph = np.asarray(problem.live, bool).shape
    nq, n_p, ng = xi.shape
    n_v = len(verts)
    nq_tot = n_v * nq
    n_band, n_s = _psi_shape_cached(problem)[:2]
    if verts != (0,) and int(n_s) != 4:
        raise ValueError(
            f"project_probes: non-scalar vertices {verts} require 4-spinor wavefunctions (n_s=4); got n_s={n_s}"
        )
    nl = left[1] - left[0]
    nk_pad = -(-n_k // n_dev) * n_dev
    nq_pad = -(-nq_tot // n_dev) * n_dev

    (grid, dev_cr, dev_cl, hoist_ul_raw, supports,
     kps_d, kinv_d, ar_d, kq_d, is_d, il_sh, il_rep) = _get_probe_tables_dev(
        problem, qpts, probe_miller, fft_grid, mesh, n_k, nk_pad, nq, nq_pad,
        left, right, n_s, n_g_sph, budget, n_v=n_v)

    m_r = int(np.prod(grid))
    eff_block = min(_BLOCK_BYTES, 0.28 * budget)
    eff_batch = min(_BATCH_BYTES, 0.14 * budget)
    prod_budget = max(64 << 20, min(int(eff_batch), budget // 4))
    if batch is None:
        lb, nlb, pb, nbt = _blocks(nl, nq, n_s, m_r, n_p)
        per_band = 2 * nq * n_s * m_r * 16
        if lb * per_band > eff_block:
            lb = int(min(nl, max(1, eff_block // per_band)))
            nlb = -(-nl // lb)
            lb = -(-nl // nlb)
        if pb * lb * n_s * m_r * 16 > prod_budget:
            pb_cap = max(1, int(prod_budget // max(1, lb * n_s * m_r * 16)))
            nbt = -(-n_p // min(pb_cap, n_p))
            pb = -(-n_p // nbt)
    else:
        lb, nlb = nl, 1
        nbt = -(-n_p // min(int(batch), n_p))
        pb = -(-n_p // nbt)

    hoist_ul = bool(hoist_ul_raw and nlb == 1)
    hoist_ul_blk = False
    if (not hoist_ul) and dev_cr and dev_cl and nq > 1 and n_p <= 16:
        one_blk_band_bytes = n_k * n_s * m_r * 16
        lb_h = int((_UL_BLK_HOIST_HBM_FRACTION * budget) // max(1, one_blk_band_bytes))
        if lb_h >= 1:
            lb_cand = min(lb, lb_h)
            nlb_cand = -(-nl // lb_cand)
            if nlb_cand <= 2:
                hoist_ul_blk = True
                if lb_cand < lb:
                    lb = -(-nl // nlb_cand)
                    nlb = nlb_cand
                    if batch is None and nbt > 1:
                        pb_cap = max(1, int(prod_budget // max(1, lb * n_s * m_r * 16)))
                        nbt = -(-n_p // min(pb_cap, n_p))
                        pb = -(-n_p // nbt)

    shard_cl = bool((hoist_ul or hoist_ul_blk) and dev_cl)
    il_arg = il_sh if (shard_cl and n_dev > 1) else il_rep

    xi_b = np.zeros((nq, nbt * pb, ng), np.complex128)
    xi_b[:, :n_p] = xi
    w_bytes = nq * nbt * pb * m_r * 16
    hoist_w = w_bytes <= int(_W_HOIST_HBM_FRACTION * budget)

    rep = NamedSharding(mesh, PartitionSpec())
    xi_reshaped = np.ascontiguousarray(xi_b.reshape(nq, nbt, pb, ng))
    if xi_reshaped.nbytes <= (512 << 20):
        xi_d = device_put_process_local(xi_reshaped, rep)
    else:
        # Stage probe sphere H2D in <= 512 MiB q-slices to respect PJRT's non-shrinking pinned host pool.
        q_step = max(1, int((512 << 20) // max(1, nbt * pb * ng * 16)))
        xi_parts = [device_put_process_local(np.ascontiguousarray(xi_reshaped[q0:min(nq, q0 + q_step)]), rep)
                    for q0 in range(0, nq, q_step)]
        xi_d = jnp.concatenate(xi_parts, axis=0)
        for _p in xi_parts:
            _p.delete()
        del xi_parts

    cr_arg, cl_arg = _get_probe_c_dev(
        problem, mesh, kps_d, n_k, nk_pad, left, right, n_band, n_s, n_g_sph, budget,
        dev_cr, shard_cl, dev_cl)

    f = _kernel(problem.read_psi_G, mesh, grid, (n_k, n_band, n_s, n_g_sph), left, right,
                nq, nq_pad, nbt, pb, n_p, lb, nlb, hoist_w, hoist_ul, dev_cr, dev_cl,
                hoist_ul_blk=hoist_ul_blk, supports=supports, vertices=verts)
    try:
        c_pad = f(kps_d, kinv_d, ar_d, kq_d, xi_d, is_d, il_arg, cr_arg, cl_arg)
    finally:
        if not xi_d.is_deleted():
            xi_d.delete()
    return _trim_c_pad(c_pad, nq_tot, nq_pad, n_k, n_p, mesh, keep_padded=keep_padded)
