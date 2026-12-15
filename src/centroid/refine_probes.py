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
  3. Share ``refine_objective._RESIDENT`` / ``_RESIDENT_K`` for full-BZ and ``_IBZ_PSI_CACHE`` + GPU G-space
     unfold for IBZ so ``WFN.h5`` is NEVER re-read during ``project_probes`` or refinement.
  4. Canonical ``kps = [0..nk_pad)`` with zero-padded ``k >= nk`` slots (zero Lustre reads on padded ranks)
     and mesh ``lax.all_to_all`` directly into ``by_q`` sharding (zero GPU-0 gather).
"""
from __future__ import annotations

from functools import lru_cache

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
from .refine_objective import (
    _fetch_ibz_parent_gpu, _g_bounds_from_miller, _ibz_g_unfold_tables, _ibz_has_scalar_gauge,
    _ibz_psi_resident, _is_id_k_mask, _psi_shape_cached, _resident,
    _resident_k_psi_cached, _resident_k_sharded, _resident_psi_cached, _smooth_box,
    _spinor_matvec_2x2, _unfold_g_one, k_minus_q,
)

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


@lru_cache(maxsize=64)
def _jit_take0_slice1(mesh, spec: PartitionSpec, b0: int, b1: int):
    """Cached index gather and axis-1 slice ``a[i, b0:b1]`` onto ``NamedSharding(mesh, spec)``."""
    sh = NamedSharding(mesh, spec)
    s0, s1 = int(b0), int(b1)

    def _take_slice(a, i):
        return a[i, s0:s1]

    return jax.jit(_take_slice, out_shardings=sh)


@lru_cache(maxsize=64)
def _jit_unfold_band_slice(mesh, b0: int, b1: int, n_g_sph: int, ibz_do_ng: bool):
    """Cached IBZ G-space unfold for band slice ``[b0, b1)`` on ``mesh``."""
    axes = tuple(mesh.axis_names)
    sh_spec = PartitionSpec(axes)
    rep_spec = PartitionSpec()
    psi_spec = PartitionSpec(None, None, None, axes) if ibz_do_ng else rep_spec
    s0, s1, ng_i, do_ng = int(b0), int(b1), int(n_g_sph), bool(ibz_do_ng)

    def _body(psi_p_loc, p_loc, s_idx_loc, s_ph_loc, d_sp_loc, tr_loc):
        return lax.map(
            lambda a: _unfold_g_one(
                _fetch_ibz_parent_gpu(psi_p_loc, a[0], s0, s1, ng_i, do_ng, axes),
                a[1], a[2], a[3], a[4]),
            (p_loc, s_idx_loc, s_ph_loc, d_sp_loc, tr_loc),
        )

    return jax.jit(shard_map(
        _body, mesh=mesh, in_specs=(psi_spec,) + (sh_spec,) * 5, out_specs=sh_spec, check_vma=False,
    ))


@lru_cache(maxsize=64)
def _jit_gather_par_sh(mesh, l0: int, l1: int, n_g_sph: int):
    """Cached ng-sharded IBZ parent gather ``all_to_all`` to k-sharded ``P(axes)``."""
    axes = tuple(mesh.axis_names)
    sh_spec = PartitionSpec(axes)
    rep_spec = PartitionSpec()
    psi_spec = PartitionSpec(None, None, None, axes)
    s0, s1, ng_i = int(l0), int(l1), int(n_g_sph)

    def _gather_par_sh(psi_p_loc, l_pos):
        p_l = psi_p_loc[l_pos, s0:s1]
        return lax.all_to_all(p_l, axes, split_axis=0, concat_axis=3, tiled=True)[..., :ng_i]

    return jax.jit(shard_map(
        _gather_par_sh, mesh=mesh, in_specs=(psi_spec, rep_spec), out_specs=sh_spec, check_vma=False,
    ))


@lru_cache(maxsize=64)
def _jit_gather_par_rep(mesh, l0: int, l1: int, n_g_sph: int):
    """Cached ng-sharded IBZ parent ``all_gather`` to replicated ``PartitionSpec()``."""
    axes = tuple(mesh.axis_names)
    rep_spec = PartitionSpec()
    psi_spec = PartitionSpec(None, None, None, axes)
    s0, s1, ng_i = int(l0), int(l1), int(n_g_sph)

    def _gather_par_rep(psi_p_loc):
        return lax.all_gather(psi_p_loc[:, s0:s1], axes, axis=3, tiled=True)[..., :ng_i]

    return jax.jit(shard_map(
        _gather_par_rep, mesh=mesh, in_specs=(psi_spec,), out_specs=rep_spec, check_vma=False,
    ))


def release_probe_caches() -> None:
    """Release all module-level probe projection GPU caches and compiled kernels."""
    _KERNEL.clear()
    _PROBE_C_CACHE.clear()
    _PROBE_TBL_CACHE.clear()
    _SLICE_Q_CACHE.clear()
    _SHARDED_PROBE_CACHE.clear()
    for fn in (
        _jit_zeros, _jit_slice_axis0, _jit_slice_axis1, _jit_slice_4d_k_b,
        _jit_take0_slice1, _jit_unfold_band_slice, _jit_gather_par_sh, _jit_gather_par_rep,
    ):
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


def _ibz_ul_host(problem, grid):
    """Build IBZ parent real-space pullback tables for ``u_l`` on ``grid`` when ``ibz_table`` is SymMaps-exact."""
    tbl = getattr(problem, "ibz_table", None)
    if tbl is None or (not getattr(tbl, "is_sym_exact", False)) or tbl.nk_ibz >= tbl.nk:
        return None
    from symmetry_maps import fft_grid_pullback_perm
    r_p = np.rint(tbl.R_uniq).astype(np.int64)
    tau_p = np.asarray(tbl.tau_uniq, dtype=np.float64)
    try:
        pb_u = fft_grid_pullback_perm(r_p, 2.0 * np.pi * tau_p, grid, validate=True)
    except (RuntimeError, ValueError):
        return None
    kpts = np.asarray(problem.kpts, dtype=np.float64)
    sign = np.where(tbl.is_trs, -1.0, 1.0)
    dk = kpts - sign[:, None] * np.einsum("ki,kij->kj", tbl.k_parent_vec, tbl.R_k)
    kg0_k = np.rint(dk).astype(np.int32)
    if float(np.max(np.abs(dk - kg0_k))) > 1e-6:
        return None
    s_ph = getattr(tbl, "ibz_kg0_phase", None)
    s_ph = np.ones(tbl.nk, dtype=np.complex128) if s_ph is None else np.asarray(s_ph, dtype=np.complex128)
    is_id_k = _is_id_k_mask(tbl) & np.all(kg0_k == 0, axis=1) & (np.abs(s_ph - 1.0) <= 1e-13)
    return (
        int(tbl.nk_ibz), np.asarray(tbl.parent_k, dtype=np.int32),
        np.asarray(tbl.k_to_ibz, dtype=np.int32), np.asarray(tbl.k_to_uniq, dtype=np.int32),
        np.ascontiguousarray(pb_u, dtype=np.int32), np.ascontiguousarray(tbl.D_spin, dtype=np.complex128),
        np.ascontiguousarray(tbl.is_trs, dtype=bool), np.ascontiguousarray(kg0_k, dtype=np.int32),
        np.ascontiguousarray(s_ph, dtype=np.complex128), np.ascontiguousarray(is_id_k, dtype=bool),
    )


def _unfold_ul_one(u_par, pb_idx, d_spin, is_trs, kg0_v, s_ph, is_id, n1: int, n2: int, n3: int):
    """Unfold one IBZ parent real-space ``u_l (lb, ns, n1, n2, n3)`` to child k via pullback + spinor + umklapp."""
    def _do(_):
        lb_i, ns_i = u_par.shape[0], u_par.shape[1]
        u_g = jnp.take(u_par.reshape(lb_i, ns_i, n1 * n2 * n3), pb_idx, axis=-1, mode="clip")
        u_g = jnp.where(is_trs, jnp.conj(u_g), u_g)
        if ns_i == 2:
            u_g = _spinor_matvec_2x2(u_g, d_spin)
        elif ns_i > 2:
            u_g = jnp.einsum("ab,lbr->lar", d_spin, u_g)
        u_g = u_g.reshape(lb_i, ns_i, n1, n2, n3)
        px = jnp.exp((-2j * jnp.pi / n1) * (kg0_v[0].astype(jnp.float64) * jnp.arange(n1, dtype=jnp.float64)))
        py = jnp.exp((-2j * jnp.pi / n2) * (kg0_v[1].astype(jnp.float64) * jnp.arange(n2, dtype=jnp.float64)))
        pz = jnp.exp((-2j * jnp.pi / n3) * (kg0_v[2].astype(jnp.float64) * jnp.arange(n3, dtype=jnp.float64)))
        return u_g * (s_ph * px[None, None, :, None, None] * py[None, None, None, :, None] * pz[None, None, None, None, :])

    return lax.cond(is_id, lambda _: u_par, _do, None)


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


# ── 1-slot cached device psi (shared with refine_objective: zero WFN re-reads!) ──────────────────────────────────────
def _get_probe_c_dev(problem, mesh, kps_d, nk: int, nk_pad: int, left, right, n_band: int, n_s: int, n_g_sph: int,
                     budget: int, dev_cr: bool, hoist_ul: bool, dev_cl: bool,
                     nk_l: int, use_ibz_l: bool, ibz_g_dev=None, ibz_psi_p=None, ibz_do_ng: bool = False):
    """1-slot cached device ``(cr_arg, cl_arg)`` reusing ``_RESIDENT``/``_RESIDENT_K``/``_IBZ_PSI_CACHE``."""
    read_psi_G = problem.read_psi_G
    axes = tuple(mesh.axis_names)
    n_dev = int(mesh.devices.size)
    (l0, l1), (r0, r1) = left, right
    nl, nb = l1 - l0, r1 - r0
    has_ibz_gpu = (ibz_psi_p is not None) and (ibz_g_dev is not None)
    key = (id(read_psi_G), mesh, int(nk), int(nk_pad), left, right, bool(dev_cr), bool(hoist_ul), bool(dev_cl),
           bool(use_ibz_l), bool(has_ibz_gpu), bool(ibz_do_ng))
    hit = _PROBE_C_CACHE.get(key)
    if hit is not None and hit[0] is read_psi_G:
        return hit[1]

    sh_spec = PartitionSpec(axes)
    rep_spec = PartitionSpec()
    rep = NamedSharding(mesh, rep_spec)
    dummy = device_put_process_local(np.zeros((1,), dtype=np.complex128), rep)

    if has_ibz_gpu:
        def _unfold_band_slice(b0: int, b1: int):
            return _jit_unfold_band_slice(mesh, b0, b1, n_g_sph, ibz_do_ng)(ibz_psi_p, *ibz_g_dev)

        cr_arg = _unfold_band_slice(r0, r1) if dev_cr else dummy

        if hoist_ul and n_dev > 1:
            if use_ibz_l:
                nk_l_pad = -(-nk_l // n_dev) * n_dev
                l_pos_d = device_put_process_local(np.arange(nk_l_pad, dtype=np.int32) % nk_l, rep)
                if ibz_do_ng:
                    cl_arg = _jit_gather_par_sh(mesh, l0, l1, n_g_sph)(ibz_psi_p, l_pos_d)
                else:
                    cl_arg = _jit_take0_slice1(mesh, sh_spec, l0, l1)(ibz_psi_p, l_pos_d)
            elif dev_cr and r0 <= l0 and l1 <= r1:
                cl_arg = (cr_arg if (l0 == r0 and l1 == r1)
                          else _jit_slice_4d_k_b(mesh, sh_spec, None, l0 - r0, l1 - r0)(cr_arg))
            else:
                cl_arg = _unfold_band_slice(l0, l1)
        elif dev_cl:
            if use_ibz_l:
                if ibz_do_ng:
                    cl_arg = _jit_gather_par_rep(mesh, l0, l1, n_g_sph)(ibz_psi_p)
                else:
                    cl_arg = _jit_slice_4d_k_b(mesh, rep_spec, None, l0, l1)(ibz_psi_p)
            elif dev_cr and r0 <= l0 and l1 <= r1:
                cl_arg = _jit_slice_4d_k_b(mesh, rep_spec, nk, l0 - r0, l1 - r0)(cr_arg)
            else:
                cl_arg = _jit_slice_4d_k_b(mesh, rep_spec, nk, None, None)(_unfold_band_slice(l0, l1))
        else:
            cl_arg = dummy
    else:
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
                          left, right, n_s: int, n_g_sph: int, budget: int):
    """1-slot cached alias-free box, compact Fourier supports, IBZ ``u_l`` / G-unfold tables, and kp index tables."""
    tbl = getattr(problem, "ibz_table", None)
    refs = (problem.miller, problem.live, problem.kpts, problem.kq, qpts, probe_miller, tbl)
    axes = tuple(mesh.axis_names)
    n_dev = int(mesh.devices.size)
    key = tuple(id(r) for r in refs) + (
        tuple(int(x) for x in fft_grid), mesh, int(nk_pad), int(nq), int(nq_pad), left, right)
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

    ibz_host = _ibz_ul_host(problem, grid)
    nk_l = ibz_host[0] if ibz_host is not None else nk

    cr_shard_bytes = (nk_pad // n_dev) * nb * n_s * n_g_sph * 16
    dev_cr = cr_shard_bytes <= int(_CR_DEV_HBM_FRACTION * budget)
    cl_bytes = nk_l * nl * n_s * n_g_sph * 16
    dev_cl = cl_bytes <= int(_CL_DEV_HBM_FRACTION * budget)
    ul_bytes = nk_l * nl * n_s * m_r * 16
    hoist_ul = dev_cl and (ul_bytes <= int(_UL_HOIST_HBM_FRACTION * budget))

    w_sups = _axis_supports(pm, None, grid)
    i_s = _flat_compact(pm, grid, w_sups)
    if ibz_host is not None:
        parent_k = ibz_host[1]
        l_sups = _axis_supports(miller[parent_k], live[parent_k], grid)
        ml_box = int(len(l_sups[0]) * len(l_sups[1]) * len(l_sups[2]))
        a_l = _flat_compact(miller[parent_k], grid, l_sups, mask=live[parent_k], dead_value=ml_box)
    else:
        l_sups = _axis_supports(miller, live, grid)
        ml_box = int(len(l_sups[0]) * len(l_sups[1]) * len(l_sups[2]))
        a_l = _flat_compact(miller, grid, l_sups, mask=live, dead_value=ml_box)
    a_r = np.transpose(_flat_compact(ar_g, grid, r_sups, mask=ar_mask), (1, 0, 2))  # (nk, nq, n_G)

    kps = np.arange(nk_pad, dtype=np.int32)                         # canonical [0..nk_pad): matches k_cache 100%
    kps_safe = np.minimum(kps, nk - 1)                              # in-bounds index for host metadata tables
    q_pad_idx = np.concatenate([np.arange(nq, dtype=np.int32), np.zeros(nq_pad - nq, dtype=np.int32)])
    kq_pad = np.asarray(problem.kq, np.int32)[q_pad_idx]            # (nq_pad, nk)

    sh = NamedSharding(mesh, PartitionSpec(axes))
    rep = NamedSharding(mesh, PartitionSpec())
    put_sh = lambda a: device_put_process_local(np.ascontiguousarray(a), sh)
    put_rep = lambda a: device_put_process_local(np.ascontiguousarray(a), rep)
    il_rep = put_rep(a_l)
    if ibz_host is not None:
        nk_l_pad = -(-nk_l // n_dev) * n_dev
        l_pad_pos = np.arange(nk_l_pad, dtype=np.int32) % nk_l
        il_sh = put_sh(a_l[l_pad_pos]) if (dev_cl and n_dev > 1) else il_rep
        ibz_ul_dev = tuple(put_rep(x) for x in ibz_host[2:])
    else:
        ibz_ul_dev = None
        il_sh = put_sh(a_l[kps_safe]) if (dev_cl and n_dev > 1) else il_rep

    ibz_g_dev = None
    if _ibz_has_scalar_gauge(tbl):
        ibz_g_host = _ibz_g_unfold_tables(tbl, miller, live, np.asarray(problem.kpts, np.float64), nk_pad)
        ibz_g_dev = tuple(put_sh(a) for a in ibz_g_host)

    entry = (
        grid, dev_cr, dev_cl, hoist_ul, (w_sups, l_sups, r_sups), nk_l,
        ibz_ul_dev, ibz_g_dev,
        put_sh(kps), put_sh(kinv.T[kps_safe]), put_sh(a_r[kps_safe]),
        put_sh(kq_pad), put_rep(i_s), il_sh, il_rep,
    )
    _PROBE_TBL_CACHE.clear()                                        # 1-slot cache: bound HBM
    _PROBE_TBL_CACHE[key] = (refs, entry)
    return entry


# ── the sharded mesh program ─────────────────────────────────────────────────────────────────────────────────────────
def _kernel(read_psi_G, mesh, grid, shapes, left, right, nq: int, nq_pad: int, nbt: int, pb: int, n_p: int,
            lb: int, nlb: int, hoist_w: bool, hoist_ul: bool, dev_cr: bool, dev_cl: bool,
            hoist_ul_blk: bool = False, supports=None, nk_l: int | None = None,
            has_ibz_ul: bool = False, ibz_stream_mode: int = 0):
    """Jitted ``shard_map`` computing ``c_pad (nq_pad, n_p, nk, L, B)`` sharded ``by_q`` via ``lax.all_to_all``.

    ``ibz_stream_mode``: 0 = no IBZ GPU stream (use ``cr_arg``/``cl_arg`` or ``io_callback``), 1 = replicated
    ``psi_p`` stream, 2 = ``ng``-sharded ``psi_p`` stream (reconstructs parents via ``lax.all_to_all`` on GPU).
    """
    n_k, _, ns, ng = shapes
    nk_l_eff = n_k if nk_l is None else int(nk_l)
    (l0, l1), (r0, r1) = left, right
    nl, nb = l1 - l0, r1 - r0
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
           sup_key, nk_l_eff, bool(has_ibz_ul), int(ibz_stream_mode))
    hit = _KERNEL.get(key)
    if hit is not None and hit[0] is read_psi_G:
        return hit[1]
    _KERNEL.clear()

    r_sh = tuple(int(len(a)) for a in r_sups)
    mr_out = int(np.prod(r_sh))
    splan_w, splan_l, plan_w, plan_ul, plan_r = _probe_sphere_plans(grid, w_sups, l_sups, r_sups, mesh)

    use_ibz_stream = ibz_stream_mode > 0
    ibz_do_ng = ibz_stream_mode == 2
    need_io_r = (not dev_cr) and (not use_ibz_stream)
    need_io_l = (not hoist_ul) and (not hoist_ul_blk) and (not dev_cl) and (not (use_ibz_stream and has_ibz_ul))
    sds_r = jax.ShapeDtypeStruct((nb, ns, ng), jnp.complex128) if need_io_r else None
    sds_l1 = jax.ShapeDtypeStruct((nl, ns, ng), jnp.complex128) if need_io_l else None
    zero_r = np.zeros((nb, ns, ng), dtype=np.complex128) if need_io_r else None
    fetch_r = (
        (lambda kp: zero_r if int(kp) >= n_k else np.asarray(read_psi_G(int(kp))[r0:r1], np.complex128))
        if need_io_r else None
    )
    fetch_l1 = (lambda k: np.asarray(read_psi_G(int(k))[l0:l1], np.complex128)) if need_io_l else None

    def _run_body(kps, kinv, i_r, kq_loc, xi, i_s, i_l, cr_arg, cl_arg, ibz_ul=None, ibz_st=None):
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

        def _get_u_for_k(u_all_src, k_l):
            if ibz_ul is None:
                return u_all_src[k_l]
            k_to_ibz, k_to_uniq, pb_u, d_spin, is_trs, kg0_k, s_ph, is_id_k = ibz_ul
            return _unfold_ul_one(
                u_all_src[k_to_ibz[k_l]], pb_u[k_to_uniq[k_l]], d_spin[k_l], is_trs[k_l],
                kg0_k[k_l], s_ph[k_l], is_id_k[k_l], n1, n2, n3)

        def _eval_u(u_blk, n_blk: int, ir_j, q_probe, crc):
            if hoist_w:
                def one_batch_w(w_b):
                    f = plan_r(w_b[:, None, None] * u_blk[None]).reshape(pb * n_blk, ns, mr_out)
                    t_g = jnp.take(f, ir_j, axis=-1, mode="clip").reshape(pb * n_blk, ns * ng)
                    out = lax.dot_general(t_g, crc, (((1,), (1,)), ((), ())))
                    return (m_r * out).reshape(pb, n_blk, nb)

                if nbt == 1:
                    return one_batch_w(q_probe)[None]
                return lax.map(one_batch_w, q_probe)

            def one_batch(xi_jb):
                w = plan_w(splan_w.scatter_to_compact(xi_jb, i_s, compact_index=True))
                f = plan_r(w[:, None, None] * u_blk[None]).reshape(pb * n_blk, ns, mr_out)
                t_g = jnp.take(f, ir_j, axis=-1, mode="clip").reshape(pb * n_blk, ns * ng)
                out = lax.dot_general(t_g, crc, (((1,), (1,)), ((), ())))
                return (m_r * out).reshape(pb, n_blk, nb)

            if nbt == 1:
                return one_batch(q_probe[0])[None]
            return lax.map(one_batch, q_probe)

        def _fetch_cr_step(a):
            if dev_cr:
                kp, ks, ir, cr = a
            elif ibz_st is not None:
                kp, ks, ir, p_j, s_idx_j, s_ph_j, d_sp_j, tr_j = a
                c_p = _fetch_ibz_parent_gpu(ibz_st[0], p_j, r0, r1, ng, ibz_do_ng, axes)
                cr = _unfold_g_one(c_p, s_idx_j, s_ph_j, d_sp_j, tr_j)
            else:
                kp, ks, ir = a
                cr = io_callback(fetch_r, sds_r, kp, ordered=False)
            return ks, ir, jnp.conj(cr.reshape(nb, ns * ng))

        probe_all = w_all if hoist_w else xi
        if dev_cr:
            kp_in = (kps, kinv, i_r, cr_arg)
        elif ibz_st is not None:
            kp_in = (kps, kinv, i_r) + ibz_st[1:]
        else:
            kp_in = (kps, kinv, i_r)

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
                    u_b_all = lax.all_gather(ub_loc, axes, axis=0, tiled=True)[:nk_l_eff]
                else:
                    u_b_all = lax.map(_make_ub_k, (cl_b[:nk_l_eff], i_l[:nk_l_eff]))

                def one_kp_blk(a):
                    ks, ir, crc = _fetch_cr_step(a)

                    def one_q_blk(q_args):
                        k_l, ir_j, q_probe = q_args
                        return _eval_u(_get_u_for_k(u_b_all, k_l), lb, ir_j, q_probe, crc)

                    return lax.map(one_q_blk, (ks, ir, probe_all))

                out_b = lax.map(one_kp_blk, kp_in)                  # (nk_loc, nq, nbt, pb, lb, nb)
                nk_loc = out_b.shape[0]
                return out_b.reshape(nk_loc, nq, nbt * pb, lb, nb)[:, :, :n_p]

            out_blks = lax.map(one_blk, jnp.arange(nlb, dtype=jnp.int32))  # (nlb, nk_loc, nq, n_p, lb, nb)
            nk_loc = out_blks.shape[1]
            out_loc = jnp.moveaxis(out_blks, 0, 3).reshape(nk_loc, nq, n_p, nl_pad, nb)[:, :, :, :nl]
        else:
            # 2b. Hoist full left-window IFFTs u_l(k_l, L, ns, n1, n2, n3) ONCE across all q, or stream
            if hoist_ul:
                def _make_ul_k(ka):
                    cl_k, il_k = ka
                    return plan_ul(splan_l.scatter_to_compact(cl_k, il_k, compact_index=True))

                if n_dev > 1:
                    ul_loc = lax.map(_make_ul_k, (cl_arg, i_l))
                    u_l_all = lax.all_gather(ul_loc, axes, axis=0, tiled=True)[:nk_l_eff]
                else:
                    u_l_all = lax.map(_make_ul_k, (cl_arg[:nk_l_eff], i_l[:nk_l_eff]))
            else:
                u_l_all = None

            def one_kp(a):
                ks, ir, crc = _fetch_cr_step(a)

                def one_q(q_args):
                    k_l, ir_j, q_probe = q_args
                    if hoist_ul:
                        return _eval_u(_get_u_for_k(u_l_all, k_l), nl, ir_j, q_probe, crc)

                    if ibz_ul is not None:
                        k_to_ibz, k_to_uniq, pb_u, d_spin, is_trs, kg0_k, s_ph, is_id_k = ibz_ul
                        p_slot = k_to_ibz[k_l]
                        if dev_cl:
                            cl = cl_arg[p_slot]
                        elif ibz_st is not None:
                            cl = _fetch_ibz_parent_gpu(ibz_st[0], p_slot, l0, l1, ng, ibz_do_ng, axes)
                        else:
                            cl = io_callback(fetch_l1, sds_l1, k_l, ordered=False)
                        il_k = i_l[p_slot]
                    else:
                        cl = cl_arg[k_l] if dev_cl else io_callback(fetch_l1, sds_l1, k_l, ordered=False)
                        il_k = i_l[k_l]

                    def _fin_u(u_raw):
                        if ibz_ul is None or ((not dev_cl) and (ibz_st is None)):
                            return u_raw
                        return _unfold_ul_one(
                            u_raw, pb_u[k_to_uniq[k_l]], d_spin[k_l], is_trs[k_l],
                            kg0_k[k_l], s_ph[k_l], is_id_k[k_l], n1, n2, n3)

                    if nlb == 1:
                        return _eval_u(
                            _fin_u(plan_ul(splan_l.scatter_to_compact(cl, il_k, compact_index=True))),
                            nl, ir_j, q_probe, crc,
                        )

                    if nl_pad > nl:
                        cl = jnp.pad(cl, ((0, nl_pad - nl), (0, 0), (0, 0)))

                    def one_block(cb):
                        return _eval_u(
                            _fin_u(plan_ul(splan_l.scatter_to_compact(cb, il_k, compact_index=True))),
                            lb, ir_j, q_probe, crc,
                        )

                    o = lax.map(one_block, cl.reshape(nlb, lb, ns, ng))
                    return jnp.moveaxis(o, 0, 2).reshape(nbt, pb, nl_pad, nb)[:, :, :nl]

                return lax.map(one_q, (ks, ir, probe_all))

            out_loc = lax.map(one_kp, kp_in)                        # (nk_loc, nq, nbt, pb, L, B)
            nk_loc = out_loc.shape[0]
            out_loc = out_loc.reshape(nk_loc, nq, nbt * pb, nl, nb)[:, :, :n_p]

        # 3. Pad q axis to nq_pad right before all_to_all (zero wasted FFTs/GEMMs on dummy q slots)
        if nq_pad > nq:
            out_loc = jnp.pad(out_loc, ((0, 0), (0, nq_pad - nq), (0, 0), (0, 0), (0, 0)))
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
    psi_st_spec = PartitionSpec(None, None, None, axes) if ibz_do_ng else rep
    st_spec = (psi_st_spec,) + (sh,) * 5
    base_specs = (sh, sh, sh, sh, rep, rep, il_spec, cr_spec, cl_spec)
    ex_specs = (((rep,) * 8,) if has_ibz_ul else ()) + ((st_spec,) if use_ibz_stream else ())

    def _entry(kps, kinv, ir, kql, xi, is_, il, cr, cl, *extra):
        pos = 0
        iu = extra[pos] if has_ibz_ul else None
        pos += int(has_ibz_ul)
        ist = extra[pos] if use_ibz_stream else None
        return _run_body(kps, kinv, ir, kql, xi, is_, il, cr, cl, iu, ist)

    f = jax.jit(shard_map(
        _entry, mesh=mesh, in_specs=base_specs + ex_specs, out_specs=sh, check_vma=False))
    _KERNEL[key] = (read_psi_G, f)
    return f


def _trs_g_gather_map(miller_src: np.ndarray, live_src: np.ndarray, k_src: np.ndarray,
                      miller_dst: np.ndarray, live_dst: np.ndarray, k_dst: np.ndarray
                      ) -> tuple[np.ndarray, np.ndarray, bool]:
    """Gather table ``(src_idx (ng,) int32, valid_dst (ng,) bool, is_bijection)`` for G-space TRS ``T``."""
    from .refine_objective import _G_PACK_OFF, _pack_g_int64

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

    target_pb = min(int(n_p), 8)
    lb_by_grid = max(1, int(grid_budget // max(1, int(n_s) * int(m_r) * 16)))
    lb_by_g = max(1, int(tg_budget // max(1, int(n_s) * int(ng_pad) * 16)))
    lb_by_c = max(1, int(c_budget // max(1, int(n_dev) * int(nr) * 16)))
    while target_pb > 4 and int(fft_budget // max(1, target_pb * int(n_s) * int(m_r) * 16)) < 4:
        target_pb = max(4, target_pb // 2)
    lb_for_pb = max(1, int(fft_budget // max(1, target_pb * int(n_s) * int(m_r) * 16)))
    lb_loc = max(1, min(-(-int(nl) // max(1, int(n_dev))), lb_by_grid, lb_by_g, lb_by_c, lb_for_pb))
    lb_tot = lb_loc * max(1, int(n_dev))

    pb_by_tg = max(1, int(tg_budget // max(1, lb_loc * int(n_s) * int(ng_pad) * 16)))
    pb_by_fft = max(1, int(fft_budget // max(1, lb_loc * int(n_s) * int(m_r) * 16)))
    pb_by_c = max(1, int(c_budget // max(1, lb_tot * int(nr) * 16)))
    pb_cap = max(1, min(int(n_p), pb_by_tg, pb_by_fft, pb_by_c))
    nbt = -(-int(n_p) // pb_cap)
    pb = -(-int(n_p) // nbt)
    xi_stage_p = max(1, min(pb, int((256 << 20) // max(1, int(ng_p) * 16))))
    return lb_loc, pb, nbt, xi_stage_p


def _sharded_probe_kernels(mesh, grid, supports, ns: int, ng: int, ng_pad: int, lb_loc: int, pb: int, nbt: int,
                           n_p: int, nr: int, xi_stage_p: int | None = None):
    """Compiled constant-shape lockstep ``shard_map`` kernels for G-sharded :func:`project_probes_sharded`.

    ``crc_loc`` stays sharded along ``G`` ``(nr, ns, ng_loc)`` (same HBM as row-sharding) so ``t_g`` crosses
    devices via ``lax.all_to_all`` (``1/P`` of ``all_gather`` NCCL volume!), followed by a local GEMM
    ``(pb * lb_tot, ns * ng_loc) @ (nr, ns * ng_loc)^T`` and a tiny ``ordered_psum`` over ``(pb, lb_tot, nr)``.
    """
    xi_p = int(pb) if xi_stage_p is None else int(xi_stage_p)
    w_sups, l_sups, r_sups = supports
    sup_key = tuple(tuple(a.tobytes() for a in s) for s in (w_sups, l_sups, r_sups))
    key = ("sharded_probe_g", mesh, tuple(int(x) for x in grid), sup_key, int(ns), int(ng), int(ng_pad),
           int(lb_loc), int(pb), int(nbt), int(n_p), int(nr), int(xi_p))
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
        # -> returns (n_p, lb_tot, nr) replicated!
        def one_b(w_b):
            f = plan_r(w_b[:, None, None] * u_l[None]).reshape(pb * lb_loc, ns, mr_out)
            t_g_loc = jnp.take(f, ir_j, axis=2, mode="clip").reshape(pb, lb_loc, ns, ng)
            t_g_pad = (jnp.pad(t_g_loc, ((0, 0), (0, 0), (0, 0), (0, ng_pad - ng)))
                       if ng_pad > ng else t_g_loc)
            t_g_sh = (lax.all_to_all(t_g_pad, axes, split_axis=3, concat_axis=1, tiled=True)
                      if n_dev > 1 else t_g_pad)
            c_part = m_r * lax.dot_general(
                t_g_sh.reshape(pb * lb_tot, ns * ng_loc),
                crc_loc.reshape(nr, ns * ng_loc),
                (((1,), (1,)), ((), ())),
            ).reshape(pb, lb_tot, nr)
            return ordered_psum(c_part, axes) if n_dev > 1 else c_part

        out = lax.map(one_b, w_q) if nbt > 1 else one_b(w_q[0])[None]
        return out.reshape(nbt * pb, lb_tot, nr)[:n_p]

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
                           card_bytes: float | None = None):
    """Lockstep, zero-``io_callback``, G-sharded ``all_to_all`` probe projection for :class:`ShardedCarriedBands`.

    * Right bands ``crc`` stay G-sharded ``(nr, ns, ng_loc)`` (same HBM as row-sharding) so ``t_g`` crosses
      devices via ``lax.all_to_all`` (``1 / P`` of ``all_gather`` NCCL volume), unblocking multi-probe
      batching ``pb`` up to ``8`` and eliminating ``gather_rows_lockstep`` host bounces via GPU-direct staging;
    * Exact spinless TRS symmetry (``ns == 1``, non-TRIM ``(k, kp)`` pairs with ``right ⊆ left``) skips
      redundant partner ``(q, -k-q)`` FFTs/GEMMs on overlapping blocks and fills them on GPU via exact transpose;
    * All H2D transfers stay strictly ``<= 256 MiB``; output is assembled in-place in ``by_q`` sharding.
    """
    from jax.sharding import SingleDeviceSharding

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
    nq_pad = -(-nq // n_dev) * n_dev
    shape_c = (nq_pad, n_p, n_k, nl, nr)
    if nl == 0 or nr == 0 or nq == 0 or n_p == 0:
        return _trim_c_pad(_zeros_c_pad_mesh(mesh, shape_c), nq, nq_pad, n_k, n_p, mesh, keep_padded=keep_padded)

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
        nl, nr, n_p, n_s, m_r, ng_pad, ng_p, n_dev, budget,
    )
    lb_tot = lb_loc * n_dev

    make_w_fn, make_ul_fn, proj_q_fn = _sharded_probe_kernels(
        mesh, grid, (w_sups, l_sups, r_sups), n_s, n_g_sph, ng_pad, lb_loc, pb, nbt, n_p, nr,
        xi_stage_p=xi_stage_p)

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

    upd_fn = _update_c_q_mesh(mesh)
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

    return _trim_c_pad(c_pad, nq, nq_pad, n_k, n_p, mesh, keep_padded=keep_padded)


def project_probes(problem, qpts, probe_miller, xi, *, fft_grid, mesh, batch=None, keep_padded: bool = False,
                   card_bytes: float | None = None):
    """Couplings ``c (n_q, P, n_k, L, B) complex128`` of the probes ``xi (n_q, P, n_g)`` (Eq. 6).

    ``c[q, p, k, m, n] = (1 / N_r) sum_r psi_mk(r) conj(psi_n,k+q(r)) w_p(r)``,
    ``w_p(r) = sum_G xi[q, p, G] exp(2 pi i (q + G) . r)``, evaluated on the exact ``3h + |g0| + 1``
    alias-free box via GWJAX's :class:`common.fourier_plan.LocalFourierPlan` with tight G-sphere supports,
    IBZ-parent ``u_l`` pullback, and zero-WFN-re-read GPU reconstruction from ``_RESIDENT_K`` / ``_IBZ_PSI_CACHE``.
    ``card_bytes``: agreed per-card memory limit across all processes (prevents multi-node compile divergence);
    falls back to :func:`centroid.refine_face.card_bytes` when omitted.
    When ``keep_padded=True`` (used by ``refine_stage`` -> ``refine_objective._q_side``), returns the
    zero-padded ``(nq_pad, P, n_k, L, B)`` array sharded ``by_q`` directly with zero copy or replication.
    Otherwise trims to ``n_q`` while preserving sharding across ``n_k`` or ``P`` whenever divisible (releasing
    the padded buffer immediately so two copies never coexist in HBM); never gathered to host.
    """
    if getattr(problem.read_psi_G, "sharded_carrier", None) is not None:
        return project_probes_sharded(
            problem, qpts, probe_miller, xi, fft_grid=fft_grid, mesh=mesh,
            keep_padded=keep_padded, card_bytes=card_bytes)
    left = tuple(int(a) for a in problem.left)
    right = tuple(int(a) for a in problem.right)
    n_dev = int(mesh.devices.size)
    from .refine_face import card_bytes as agreed_card_bytes
    budget = float(agreed_card_bytes(mesh, card_bytes))
    n_k, n_g_sph = np.asarray(problem.live, bool).shape
    nq, n_p, ng = xi.shape
    n_band, n_s = _psi_shape_cached(problem)[:2]
    nl = left[1] - left[0]
    nk_pad = -(-n_k // n_dev) * n_dev
    nq_pad = -(-nq // n_dev) * n_dev

    (grid, dev_cr, dev_cl, hoist_ul_raw, supports, nk_l,
     ibz_ul_dev, ibz_g_dev,
     kps_d, kinv_d, ar_d, kq_d, is_d, il_sh, il_rep) = _get_probe_tables_dev(
        problem, qpts, probe_miller, fft_grid, mesh, n_k, nk_pad, nq, nq_pad,
        left, right, n_s, n_g_sph, budget)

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
    if (not hoist_ul) and dev_cr and dev_cl and nq > 1 and (n_p <= 16 or ibz_ul_dev is not None):
        one_blk_band_bytes = nk_l * n_s * m_r * 16
        lb_h = int((_UL_BLK_HOIST_HBM_FRACTION * budget) // max(1, one_blk_band_bytes))
        if lb_h >= 1:
            lb_cand = min(lb, lb_h)
            nlb_cand = -(-nl // lb_cand)
            if nlb_cand <= (4 if ibz_ul_dev is not None else 2):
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

    # Populate / reuse _IBZ_PSI_CACHE when IBZ table has scalar gauge (zero WFN.h5 re-reads!)
    tbl = getattr(problem, "ibz_table", None)
    ibz_psi_p = None
    ibz_do_ng = False
    if ibz_g_dev is not None and tbl is not None:
        ibz_do_ng = (n_dev > 1) and (n_g_sph >= 4 * n_dev)
        g_bounds = _g_bounds_from_miller(problem.miller, np.asarray(problem.live, dtype=bool))
        psi_ibz, _ = _ibz_psi_resident(problem, tbl, mesh, g_bounds, shard_ng=ibz_do_ng)
        ibz_psi_p = psi_ibz[0]

    cr_arg, cl_arg = _get_probe_c_dev(
        problem, mesh, kps_d, n_k, nk_pad, left, right, n_band, n_s, n_g_sph, budget,
        dev_cr, shard_cl, dev_cl, nk_l, use_ibz_l=(ibz_ul_dev is not None),
        ibz_g_dev=ibz_g_dev, ibz_psi_p=ibz_psi_p, ibz_do_ng=ibz_do_ng)

    has_ibz_ul = ibz_ul_dev is not None
    need_ibz_stream = (ibz_psi_p is not None) and (
        (not dev_cr) or ((not hoist_ul) and (not hoist_ul_blk) and (not dev_cl))
    )
    ibz_stream_mode = (2 if ibz_do_ng else 1) if need_ibz_stream else 0
    f = _kernel(problem.read_psi_G, mesh, grid, (n_k, n_band, n_s, n_g_sph), left, right,
                nq, nq_pad, nbt, pb, n_p, lb, nlb, hoist_w, hoist_ul, dev_cr, dev_cl,
                hoist_ul_blk=hoist_ul_blk, supports=supports, nk_l=nk_l,
                has_ibz_ul=has_ibz_ul, ibz_stream_mode=ibz_stream_mode)
    extra = ((ibz_ul_dev,) if has_ibz_ul else ()) + (
        ((ibz_psi_p,) + ibz_g_dev,) if need_ibz_stream else ()
    )
    c_pad = f(kps_d, kinv_d, ar_d, kq_d, xi_d, is_d, il_arg, cr_arg, cl_arg, *extra)
    return _trim_c_pad(c_pad, nq, nq_pad, n_k, n_p, mesh, keep_padded=keep_padded)
