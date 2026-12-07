"""Coulomb-coloured probes of the pair-density space for the refinement objective.

The trace ``tr[(1 - Pi_q) V_q]``, ``V_q = Z_q^dag v_q Z_q``, is estimated from probe fields
``w_p(r) = sum_G xi[q, p, G] exp(2 pi i (q + G) . r)`` whose covariance is ``diag(v_q(G))``: with the couplings
``c_p[P] = <rho_P | w_p>`` one has ``E[sum_p c_p c_p^dag] = V_q`` (Eqs. 6-7).  ``draw_probes`` draws ``xi`` (host);
``project_probes`` is the mesh program that projects them onto the pair densities.  The interaction ``v_q(G)`` is
data (``sqrt_v``, from the ``vcoul`` service, head and truncation as GW uses them): no Coulomb formula lives here.

Roofline upgrades (folded from ``e3e9ce011``):
  1. Hoist probe IFFTs ``w(q, p, r)`` OUT of ``one_kp`` (eliminates ``nk / P`` x redundant probe IFFTs).
  2. Hoist left-window IFFTs ``u_l(k, r)`` ONCE across all ``q`` (sharded across devices + ``all_gather``
     when ``n_dev > 1``, eliminating ``nq`` x redundant left IFFTs and blocking ``io_callback`` stalls).
  3. Wave 11 Fix #4: strict 1-slot cached device-resident ``psi`` shared with ``refine_objective``
     (zero per-call D2H/H2D bounce; clean byte-guarded fallback to ``io_callback`` when over HBM budget).
  4. Mesh ``lax.all_to_all`` directly into ``by_q`` sharding (zero GPU-0 gather).
"""
from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax, shard_map
from jax.experimental import io_callback
from jax.sharding import NamedSharding, PartitionSpec

from common.collectives import device_put_process_local
from common.fourier_plan import LocalFourierPlan
from .refine_objective import (
    _is_id_k_mask, _psi_shape_cached, _rank_hbm_budget_bytes, _resident_psi_cached, _spinor_matvec_2x2, k_minus_q,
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
_SLICE_Q_CACHE: dict = {}   # jitted slice c_pad[:nq] when nq % n_dev != 0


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
def _flat(g, grid):
    """Signed integer G ``(..., 3)`` -> flat C-order index of ``G mod grid``, ``(...,)`` int32."""
    n = np.asarray(grid, np.int64)
    g = np.asarray(g, np.int64)
    return (((g[..., 0] % n[0]) * n[1] + (g[..., 1] % n[1])) * n[2] + (g[..., 2] % n[2])).astype(np.int32)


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


def _flat_compact(g_int: np.ndarray, grid, sups, mask: np.ndarray | None = None) -> np.ndarray:
    """Map signed Miller ``(..., 3)`` into compact C-order box ``(len(s0), len(s1), len(s2))`` (dead -> 0)."""
    n = np.asarray(grid, dtype=np.int64)
    g = np.asarray(g_int, dtype=np.int64)
    s0, s1, s2 = sups
    k1, k2 = len(s1), len(s2)
    i0 = np.searchsorted(s0, np.mod(g[..., 0], n[0]))
    i1 = np.searchsorted(s1, np.mod(g[..., 1], n[1]))
    i2 = np.searchsorted(s2, np.mod(g[..., 2], n[2]))
    flat = ((i0 * k1 + i1) * k2 + i2).astype(np.int32)
    return np.where(np.asarray(mask, dtype=bool), flat, np.int32(0)) if mask is not None else flat


def _choose_box_perm(grid, r_sups) -> tuple[int, int, int]:
    """Keep canonical ``(0, 1, 2)`` box axis order.

    ``kPair`` cuBLASDx fusion is restricted to 2D plans (``d == 2``) so 3D probe boxes always run
    on precompiled cuBLAS ZGEMM + 1D cuFFT with the long axis on axis 2 (no strided axis-0 host loop).
    """
    del grid, r_sups
    return (0, 1, 2)


def _ibz_ul_host(problem, grid_p, axis_perm: tuple[int, int, int]):
    """Build IBZ parent real-space pullback tables for ``u_l`` on permuted box ``grid_p`` when ``ibz_table`` is SymMaps-exact."""
    tbl = getattr(problem, "ibz_table", None)
    if tbl is None or (not getattr(tbl, "is_sym_exact", False)) or tbl.nk_ibz >= tbl.nk:
        return None
    from symmetry_maps import fft_grid_pullback_perm
    p_idx = np.asarray(axis_perm, dtype=np.int64)
    r_p = np.rint(tbl.R_uniq).astype(np.int64)[:, p_idx, :][:, :, p_idx]
    tau_p = np.asarray(tbl.tau_uniq, dtype=np.float64)[:, p_idx]
    try:
        pb_u = fft_grid_pullback_perm(r_p, 2.0 * np.pi * tau_p, grid_p, validate=True)
    except (RuntimeError, ValueError):
        return None
    kpts = np.asarray(problem.kpts, dtype=np.float64)
    sign = np.where(tbl.is_trs, -1.0, 1.0)
    dk = kpts - sign[:, None] * np.einsum("ki,kij->kj", tbl.k_parent_vec, tbl.R_k)
    kg0_k = np.rint(dk).astype(np.int32)
    if float(np.max(np.abs(dk - kg0_k))) > 1e-6:
        return None
    kg0_p = np.ascontiguousarray(kg0_k[:, p_idx], dtype=np.int32)
    s_ph = getattr(tbl, "ibz_kg0_phase", None)
    if s_ph is None:
        s_ph = np.ones(tbl.nk, dtype=np.complex128)
    else:
        s_ph = np.asarray(s_ph, dtype=np.complex128)
    is_id_k = _is_id_k_mask(tbl) & np.all(kg0_p == 0, axis=1) & (np.abs(s_ph - 1.0) <= 1e-13)
    return (
        int(tbl.nk_ibz), np.asarray(tbl.parent_k, dtype=np.int32),
        np.asarray(tbl.k_to_ibz, dtype=np.int32), np.asarray(tbl.k_to_uniq, dtype=np.int32),
        np.ascontiguousarray(pb_u, dtype=np.int32), np.ascontiguousarray(tbl.D_spin, dtype=np.complex128),
        np.ascontiguousarray(tbl.is_trs, dtype=bool), kg0_p,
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


def _smooth(n: int) -> int:
    """Smallest integer ``>= n`` with prime factors 2, 3, 5, 7 only."""
    while True:
        m = n
        for p in (2, 3, 5, 7):
            while m % p == 0:
                m //= p
        if m == 1:
            return n
        n += 1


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
    # Injectivity bounds for each individual sphere
    need = np.maximum(p_hi - p_lo + 1, (hi - lo + 1).max(axis=0))
    # Exact non-aliasing: G_p + G_l - (G_r - g0) != m * N for all m != 0
    for j in range(len(kinv)):
        lo_l, hi_l = lo[kinv[j]], hi[kinv[j]]
        pos_max = (p_hi[None, :] + hi_l - lo + g0[j]).max(axis=0)
        neg_max = (hi - g0[j] - lo_l - p_lo[None, :]).max(axis=0)
        need = np.maximum(need, np.maximum(pos_max, neg_max) + 1)
    return tuple(int(min(int(n), _smooth(int(x)))) for n, x in zip(fft_grid, need))


def _flat_pair_schedule(nk: int, nq: int, nq_pad: int, n_dev: int, kinv: np.ndarray):
    """Balanced flat ``(kp, q)`` work schedule across ``n_dev`` ranks (zero ``nk % n_dev`` padding waste).

    Pairs are ordered by ``kp`` first so each compute rank only holds ``<= ceil(np_loc / nq) + 1``
    distinct ``c_r(kp)`` k-points in HBM, and exchanged into ``by_q`` sharding via one compact ``all_to_all``.
    """
    n_tot = nk * nq
    np_loc = -(-n_tot // n_dev)
    nq_loc = nq_pad // n_dev
    # Assign each real pair t = kp * nq + q to compute rank src = t // np_loc
    pair_kp_slot = np.zeros((n_dev, np_loc), dtype=np.int32)
    pair_q = np.zeros((n_dev, np_loc), dtype=np.int32)
    pair_k = np.zeros((n_dev, np_loc), dtype=np.int32)
    pair_valid = np.zeros((n_dev, np_loc), dtype=bool)
    cr_k_lists: list[list[int]] = []
    send_buckets: list[list[list[int]]] = [[[] for _ in range(n_dev)] for _ in range(n_dev)]
    recv_meta: list[list[list[tuple[int, int]]]] = [[[] for _ in range(n_dev)] for _ in range(n_dev)]

    for src in range(n_dev):
        t0 = src * np_loc
        t1 = min(n_tot, t0 + np_loc)
        k_map: dict[int, int] = {}
        k_list: list[int] = []
        for pos, t in enumerate(range(t0, t1)):
            kp = t // nq
            q = t % nq
            if kp not in k_map:
                k_map[kp] = len(k_list)
                k_list.append(kp)
            pair_kp_slot[src, pos] = k_map[kp]
            pair_q[src, pos] = q
            pair_k[src, pos] = int(kinv[q, kp])
            pair_valid[src, pos] = True
            dst = q // nq_loc
            send_buckets[src][dst].append(pos)
            recv_meta[dst][src].append((q - dst * nq_loc, int(kinv[q, kp])))
        if not k_list:
            k_list.append(0)
        cr_k_lists.append(k_list)

    nk_loc_cr = max(len(kl) for kl in cr_k_lists)
    cr_k_idx = np.zeros((n_dev, nk_loc_cr), dtype=np.int32)
    for src, kl in enumerate(cr_k_lists):
        cr_k_idx[src, :len(kl)] = kl

    max_send = max(1, max(len(b) for row in send_buckets for b in row))
    # Index into (np_loc + 1) array where slot np_loc is zero
    send_idx = np.full((n_dev, n_dev, max_send), np_loc, dtype=np.int32)
    for src in range(n_dev):
        for dst in range(n_dev):
            b = send_buckets[src][dst]
            if b:
                send_idx[src, dst, :len(b)] = b

    # Receiver scatter coordinates into (nq_loc, nk + 1) flattened -> dummy slot is index nq_loc * nk (last)
    n_recv = n_dev * max_send
    recv_flat = np.full((n_dev, n_recv), nq_loc * (nk + 1) - 1, dtype=np.int32)
    recv_valid = np.zeros((n_dev, n_recv), dtype=bool)
    for dst in range(n_dev):
        for src in range(n_dev):
            for j, (ql, k_i) in enumerate(recv_meta[dst][src]):
                slot = src * max_send + j
                recv_flat[dst, slot] = ql * (nk + 1) + k_i
                recv_valid[dst, slot] = True

    pair_kp_glob = np.zeros((n_dev, np_loc), dtype=np.int32)
    for src in range(n_dev):
        pair_kp_glob[src] = cr_k_idx[src, pair_kp_slot[src]]

    return (
        np_loc, nk_loc_cr, max_send,
        cr_k_idx.reshape(-1),
        pair_kp_slot, pair_kp_glob, pair_q, pair_k,
        send_idx, recv_flat, recv_valid,
    )


# ── 1-slot cached device psi and index tables (Wave 11 Fix #4) ────────────────────────────────────────────────────
def _get_probe_c_dev(problem, mesh, kps, kps_d, nk: int, nk_pad: int, left, right, n_s: int, n_g_sph: int,
                     dev_cr: bool, hoist_ul: bool, dev_cl: bool,
                     l_k_idx=None, l_k_idx_d=None):
    """1-slot cached device ``(cr_arg, cl_arg)`` reusing ``refine_objective._RESIDENT`` when already loaded."""
    read_psi_G = problem.read_psi_G
    axes = tuple(mesh.axis_names)
    n_dev = int(mesh.devices.size)
    (l0, l1), (r0, r1) = left, right
    nl, nb = l1 - l0, r1 - r0
    kps_tag = tuple(int(x) for x in kps)
    l_tag = None if l_k_idx is None else tuple(int(x) for x in l_k_idx)
    key = (id(read_psi_G), mesh, int(nk), kps_tag, left, right, bool(dev_cr), bool(hoist_ul), bool(dev_cl), l_tag)
    hit = _PROBE_C_CACHE.get(key)
    if hit is not None and hit[0] is read_psi_G:
        return hit[1]

    sh = NamedSharding(mesh, PartitionSpec(axes))
    rep = NamedSharding(mesh, PartitionSpec())
    psi_rep = _resident_psi_cached(problem, mesh)
    kps_is_id = (len(kps) == nk) and np.array_equal(kps, np.arange(nk, dtype=np.int32))

    if dev_cr:
        if psi_rep is not None:
            if kps_is_id:
                cr_arg = jax.jit(lambda a: a[:, r0:r1], out_shardings=sh)(psi_rep)
            else:
                kps_rep = device_put_process_local(kps, rep)
                cr_arg = jax.jit(lambda a, i: a[i, r0:r1], out_shardings=sh)(psi_rep, kps_rep)
        else:
            sds_r = jax.ShapeDtypeStruct((nb, n_s, n_g_sph), jnp.complex128)
            fetch_r = lambda kp: np.asarray(read_psi_G(int(kp))[r0:r1], np.complex128)

            def load_r(k_loc):
                return lax.map(lambda kp: io_callback(fetch_r, sds_r, kp, ordered=False), k_loc)

            cr_arg = jax.jit(shard_map(
                load_r, mesh=mesh, in_specs=(PartitionSpec(axes),), out_specs=PartitionSpec(axes),
                check_vma=False))(kps_d)
    else:
        cr_arg = device_put_process_local(np.zeros((1,), dtype=np.complex128), rep)

    use_ibz_l = l_k_idx is not None
    if hoist_ul and n_dev > 1:
        if (not use_ibz_l) and dev_cr and kps_is_id and r0 <= l0 and l1 <= r1:
            cl_arg = jax.jit(lambda a: a[:, l0 - r0:l1 - r0], out_shardings=sh)(cr_arg)
        elif psi_rep is not None:
            idx_l_use = l_k_idx if use_ibz_l else np.arange(nk_pad, dtype=np.int32) % nk
            if (not use_ibz_l) and nk_pad == nk:
                cl_arg = jax.jit(lambda a: a[:, l0:l1], out_shardings=sh)(psi_rep)
            else:
                idx_rep = device_put_process_local(idx_l_use, rep)
                cl_arg = jax.jit(lambda a, i: a[i, l0:l1], out_shardings=sh)(psi_rep, idx_rep)
        else:
            sds_l = jax.ShapeDtypeStruct((nl, n_s, n_g_sph), jnp.complex128)
            fetch_l = lambda k: np.asarray(read_psi_G(int(k))[l0:l1], np.complex128)

            def load_l_sh(k_loc):
                return lax.map(lambda k: io_callback(fetch_l, sds_l, k, ordered=False), k_loc)

            k_l_d = l_k_idx_d if use_ibz_l else device_put_process_local(np.arange(nk_pad, dtype=np.int32) % nk, sh)
            cl_arg = jax.jit(shard_map(
                load_l_sh, mesh=mesh, in_specs=(PartitionSpec(axes),), out_specs=PartitionSpec(axes),
                check_vma=False))(k_l_d)
    elif dev_cl:
        if psi_rep is not None:
            if use_ibz_l:
                idx_rep = device_put_process_local(l_k_idx, rep)
                cl_arg = jax.jit(lambda a, i: a[i, l0:l1], out_shardings=rep)(psi_rep, idx_rep)
            else:
                cl_arg = jax.jit(lambda a: a[:, l0:l1], out_shardings=rep)(psi_rep)
        else:
            sds_l = jax.ShapeDtypeStruct((nl, n_s, n_g_sph), jnp.complex128)
            fetch_l = lambda k: np.asarray(read_psi_G(int(k))[l0:l1], np.complex128)
            ks_l = device_put_process_local(
                np.asarray(l_k_idx, dtype=np.int32) if use_ibz_l else np.arange(nk, dtype=np.int32), rep)

            def load_l_rep(k_all):
                return lax.map(lambda k: io_callback(fetch_l, sds_l, k, ordered=False), k_all)

            cl_arg = jax.jit(shard_map(
                load_l_rep, mesh=mesh, in_specs=(PartitionSpec(),), out_specs=PartitionSpec(), check_vma=False))(ks_l)
    else:
        cl_arg = device_put_process_local(np.zeros((1,), dtype=np.complex128), rep)

    _PROBE_C_CACHE.clear()                                          # 1-slot cache: release prior mesh immediately
    _PROBE_C_CACHE[key] = (read_psi_G, (cr_arg, cl_arg))
    return cr_arg, cl_arg


def _get_probe_tables_dev(problem, qpts, probe_miller, fft_grid, mesh, nk: int, nk_pad: int, nq: int, nq_pad: int,
                          left, right, n_s: int, n_g_sph: int, budget: int):
    """1-slot cached alias-free permuted grid, compact Fourier supports, IBZ ``u_l`` tables, and flat/kp index tables."""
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
    grid_raw = _alias_free_box(miller, live, pm, kinv, g0, fft_grid)
    ar_g_raw = miller[None] - g0[:, :, None, :]                     # (nq, nk, n_G, 3)
    ar_mask = np.broadcast_to(live[None], (nq, nk, n_g_sph))
    r_sups_raw = _axis_supports(ar_g_raw, ar_mask, grid_raw)
    axis_perm = _choose_box_perm(grid_raw, r_sups_raw)
    p_idx = np.asarray(axis_perm, dtype=np.int64)
    grid = (grid_raw[axis_perm[0]], grid_raw[axis_perm[1]], grid_raw[axis_perm[2]])
    m_r = int(np.prod(grid))
    nl, nb = left[1] - left[0], right[1] - right[0]

    miller_p = miller[..., p_idx]
    pm_p = pm[..., p_idx]
    ar_g_p = ar_g_raw[..., p_idx]

    ibz_host = _ibz_ul_host(problem, grid, axis_perm)
    nk_l = ibz_host[0] if ibz_host is not None else nk

    cr_shard_bytes = (nk_pad // n_dev) * nb * n_s * n_g_sph * 16
    dev_cr = cr_shard_bytes <= int(_CR_DEV_HBM_FRACTION * budget)
    cl_bytes = nk_l * nl * n_s * n_g_sph * 16
    dev_cl = cl_bytes <= int(_CL_DEV_HBM_FRACTION * budget)
    ul_bytes = nk_l * nl * n_s * m_r * 16
    hoist_ul = dev_cl and (ul_bytes <= int(_UL_HOIST_HBM_FRACTION * budget))

    # Tight per-axis supports on permuted grid (GEMM axes at (-2, -1) for fused cuBLASDx!)
    w_sups = _axis_supports(pm_p, None, grid)
    i_s = _flat_compact(pm_p, grid, w_sups)
    if ibz_host is not None:
        parent_k = ibz_host[1]
        l_sups = _axis_supports(miller_p[parent_k], live[parent_k], grid)
        a_l = _flat_compact(miller_p[parent_k], grid, l_sups, mask=live[parent_k])
    else:
        l_sups = _axis_supports(miller_p, live, grid)
        a_l = _flat_compact(miller_p, grid, l_sups, mask=live)
    r_sups = (r_sups_raw[axis_perm[0]], r_sups_raw[axis_perm[1]], r_sups_raw[axis_perm[2]])
    a_r = np.transpose(_flat_compact(ar_g_p, grid, r_sups, mask=ar_mask), (1, 0, 2))  # (nk, nq, n_G)

    kps = np.arange(nk_pad, dtype=np.int32) % nk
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
        l_k_sh = ibz_host[1][l_pad_pos]
        l_k_rep = ibz_host[1]
        l_k_sh_d = put_sh(l_k_sh)
        il_sh = put_sh(a_l[l_pad_pos]) if (dev_cl and n_dev > 1) else il_rep
        ibz_ul_dev = tuple(put_rep(x) for x in ibz_host[2:])
    else:
        l_k_sh = l_k_rep = l_k_sh_d = ibz_ul_dev = None
        il_sh = put_sh(a_l[kps]) if (dev_cl and n_dev > 1) else il_rep

    # Flat (kp, q) balanced sharding when dev_cr=True and nk % n_dev != 0 (eliminates 33% CrI3 padding waste!)
    use_flat_pairs = bool(dev_cr and n_dev > 1 and (nk % n_dev != 0))
    if use_flat_pairs:
        (np_loc, nk_loc_cr, max_send, cr_k_idx,
         p_kp_slot, p_kp_glob, p_q, p_k, send_idx, recv_flat, recv_valid) = _flat_pair_schedule(
            nk, nq, nq_pad, n_dev, kinv)
        a_r_pair = a_r[p_kp_glob, p_q]                              # (n_dev, np_loc, n_G)
        flat_pack = (
            (int(np_loc), int(nk_loc_cr), int(max_send)),
            cr_k_idx, put_sh(cr_k_idx),
            (put_sh(p_kp_slot), put_sh(p_q), put_sh(p_k), put_sh(a_r_pair),
             put_sh(send_idx), put_sh(recv_flat), put_sh(recv_valid)),
        )
    else:
        flat_pack = None

    entry = (
        grid, dev_cr, dev_cl, hoist_ul, (w_sups, l_sups, r_sups), nk_l,
        l_k_sh, l_k_rep, l_k_sh_d, ibz_ul_dev, flat_pack,
        kps, put_sh(kps), put_sh(kinv.T[kps]), put_sh(a_r[kps]),
        put_sh(kq_pad), put_rep(i_s), il_sh, il_rep,
    )
    _PROBE_TBL_CACHE.clear()                                        # 1-slot cache: bound HBM
    _PROBE_TBL_CACHE[key] = (refs, entry)
    return entry


# ── the sharded mesh program ─────────────────────────────────────────────────────────────────────────────────────────
def _kernel(read_psi_G, mesh, grid, shapes, left, right, nq: int, nq_pad: int, nbt: int, pb: int, n_p: int,
            lb: int, nlb: int, hoist_w: bool, hoist_ul: bool, dev_cr: bool, dev_cl: bool,
            hoist_ul_blk: bool = False, supports=None, nk_l: int | None = None, has_ibz_ul: bool = False,
            flat_meta=None):
    """Jitted ``shard_map`` computing ``c_pad (nq_pad, n_p, nk, L, B)`` sharded ``by_q`` via ``lax.all_to_all``.

    Uses GWJAX's :class:`common.fourier_plan.LocalFourierPlan` on the cuBLASDx-aligned permuted alias-free
    box with tight per-axis G-sphere supports, optional IBZ-parent ``u_l`` real-space pullback, and flat
    ``(kp, q)`` load balancing when ``nk % n_dev != 0`` and ``dev_cr=True``.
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
           sup_key, nk_l_eff, bool(has_ibz_ul), flat_meta)
    hit = _KERNEL.get(key)
    if hit is not None and hit[0] is read_psi_G:
        return hit[1]
    _KERNEL.clear()

    w_sh = tuple(int(len(a)) for a in w_sups)
    l_sh = tuple(int(len(a)) for a in l_sups)
    r_sh = tuple(int(len(a)) for a in r_sups)
    mw, ml_box, mr_out = int(np.prod(w_sh)), int(np.prod(l_sh)), int(np.prod(r_sh))

    plan_w = LocalFourierPlan(
        grid, (-3, -2, -1), sign=+1, norm="backward",
        in_support={-3: w_sups[0], -2: w_sups[1], -1: w_sups[2]}, mesh=mesh)
    plan_ul = LocalFourierPlan(
        grid, (-3, -2, -1), sign=+1, norm="backward",
        in_support={-3: l_sups[0], -2: l_sups[1], -1: l_sups[2]}, mesh=mesh)
    plan_r = LocalFourierPlan(
        grid, (-3, -2, -1), sign=-1, norm="backward",
        out_support={-3: r_sups[0], -2: r_sups[1], -1: r_sups[2]}, mesh=mesh)

    need_io_r = not dev_cr
    need_io_l = (not hoist_ul) and (not hoist_ul_blk) and (not dev_cl)
    sds_r = jax.ShapeDtypeStruct((nb, ns, ng), jnp.complex128) if need_io_r else None
    sds_l1 = jax.ShapeDtypeStruct((nl, ns, ng), jnp.complex128) if need_io_l else None
    fetch_r = (lambda kp: np.asarray(read_psi_G(int(kp))[r0:r1], np.complex128)) if need_io_r else None
    fetch_l1 = (lambda k: np.asarray(read_psi_G(int(k))[l0:l1], np.complex128)) if need_io_l else None

    def _run_body(kps, kinv, i_r, kq_loc, xi, i_s, i_l, cr_arg, cl_arg, ibz_ul=None, flat_in=None):
        # 1. Hoist probe IFFTs w(q, ..., pb, n1, n2, n3) ONCE outside work loops
        if hoist_w:
            if nbt == 1:
                def _make_w_q1(xi_q):
                    wb = jnp.zeros((pb, mw), xi_q.dtype).at[:, i_s].add(xi_q)
                    return plan_w(wb.reshape(pb, w_sh[0], w_sh[1], w_sh[2]))

                w_all = lax.map(_make_w_q1, xi[:, 0])               # (nq, pb, n1, n2, n3)
            else:
                def _make_w_q(xi_q):
                    def _make_w_b(xi_b):
                        wb = jnp.zeros((pb, mw), xi_b.dtype).at[:, i_s].add(xi_b)
                        return plan_w(wb.reshape(pb, w_sh[0], w_sh[1], w_sh[2]))

                    return lax.map(_make_w_b, xi_q)

                w_all = lax.map(_make_w_q, xi)                      # (nq, nbt, pb, n1, n2, n3)
        else:
            w_all = None

        def _get_u_for_k(u_all_src, k_l):
            if ibz_ul is None:
                return u_all_src[k_l]
            k_to_ibz, k_to_uniq, pb_u, d_spin, is_trs, kg0_k, s_ph, is_id_k = ibz_ul
            p_slot = k_to_ibz[k_l]
            return _unfold_ul_one(
                u_all_src[p_slot], pb_u[k_to_uniq[k_l]], d_spin[k_l], is_trs[k_l],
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
                wb = jnp.zeros((pb, mw), u_blk.dtype).at[:, i_s].add(xi_jb)
                w = plan_w(wb.reshape(pb, w_sh[0], w_sh[1], w_sh[2]))
                f = plan_r(w[:, None, None] * u_blk[None]).reshape(pb * n_blk, ns, mr_out)
                t_g = jnp.take(f, ir_j, axis=-1, mode="clip").reshape(pb * n_blk, ns * ng)
                out = lax.dot_general(t_g, crc, (((1,), (1,)), ((), ())))
                return (m_r * out).reshape(pb, n_blk, nb)

            if nbt == 1:
                return one_batch(q_probe[0])[None]
            return lax.map(one_batch, q_probe)

        probe_all = w_all if hoist_w else xi

        if flat_in is not None:
            # Flat (kp, q) balanced work distribution across all P ranks (zero nk % P waste!)
            np_loc_f, _, max_send = flat_meta
            nq_loc_f = nq_pad // n_dev
            p_kp_slot, p_q, p_k, ar_p, send_idx_l, recv_flat_l, recv_valid_l = (x[0] for x in flat_in)
            crc_all = jnp.conj(cr_arg.reshape(cr_arg.shape[0], nb, ns * ng))

            if hoist_ul_blk:
                cl_pad = (jnp.pad(cl_arg, ((0, 0), (0, nl_pad - nl), (0, 0), (0, 0)))
                          if nl_pad > nl else cl_arg)

                def _one_blk_flat(b):
                    cl_b = lax.dynamic_slice_in_dim(cl_pad, b * lb, lb, axis=1)

                    def _make_ub_k(ka):
                        cb_k, il_k = ka
                        box = jnp.zeros((lb, ns, ml_box), cb_k.dtype).at[:, :, il_k].add(cb_k)
                        return plan_ul(box.reshape(lb, ns, l_sh[0], l_sh[1], l_sh[2]))

                    ub_loc = lax.map(_make_ub_k, (cl_b, i_l))
                    u_b_all = lax.all_gather(ub_loc, axes, axis=0, tiled=True)[:nk_l_eff]

                    def _one_pair_b(a):
                        kps_i, q_i, k_l, ir_i = a
                        return _eval_u(_get_u_for_k(u_b_all, k_l), lb, ir_i, probe_all[q_i], crc_all[kps_i])

                    out_b = lax.map(_one_pair_b, (p_kp_slot, p_q, p_k, ar_p))
                    return out_b.reshape(np_loc_f, nbt * pb, lb, nb)[:, :n_p]

                out_blks = lax.map(_one_blk_flat, jnp.arange(nlb, dtype=jnp.int32))
                out_pairs = jnp.moveaxis(out_blks, 0, 2).reshape(np_loc_f, n_p, nl_pad, nb)[:, :, :nl]
            else:
                if hoist_ul:
                    def _make_ul_k(ka):
                        cl_k, il_k = ka
                        box = jnp.zeros((nl, ns, ml_box), cl_k.dtype).at[:, :, il_k].add(cl_k)
                        return plan_ul(box.reshape(nl, ns, l_sh[0], l_sh[1], l_sh[2]))

                    ul_loc = lax.map(_make_ul_k, (cl_arg, i_l))
                    u_l_all = lax.all_gather(ul_loc, axes, axis=0, tiled=True)[:nk_l_eff]
                else:
                    u_l_all = None

                def _one_pair(a):
                    kps_i, q_i, k_l, ir_i = a
                    crc = crc_all[kps_i]
                    q_probe = probe_all[q_i]
                    if hoist_ul:
                        return _eval_u(_get_u_for_k(u_l_all, k_l), nl, ir_i, q_probe, crc)
                    if ibz_ul is not None:
                        k_to_ibz, k_to_uniq, pb_u, d_spin, is_trs, kg0_k, s_ph, is_id_k = ibz_ul
                        p_slot = k_to_ibz[k_l]
                        cl = cl_arg[p_slot] if dev_cl else io_callback(fetch_l1, sds_l1, k_l, ordered=False)
                        il_k = i_l[p_slot]
                    else:
                        cl = cl_arg[k_l] if dev_cl else io_callback(fetch_l1, sds_l1, k_l, ordered=False)
                        il_k = i_l[k_l]

                    def _fin_u(u_raw):
                        if ibz_ul is None or (not dev_cl):
                            return u_raw
                        return _unfold_ul_one(
                            u_raw, pb_u[k_to_uniq[k_l]], d_spin[k_l], is_trs[k_l],
                            kg0_k[k_l], s_ph[k_l], is_id_k[k_l], n1, n2, n3)

                    if nlb == 1:
                        box = jnp.zeros((nl, ns, ml_box), cl.dtype).at[:, :, il_k].add(cl)
                        return _eval_u(_fin_u(plan_ul(box.reshape(nl, ns, l_sh[0], l_sh[1], l_sh[2]))), nl, ir_i, q_probe, crc)
                    if nl_pad > nl:
                        cl = jnp.pad(cl, ((0, nl_pad - nl), (0, 0), (0, 0)))

                    def one_block(cb):
                        box = jnp.zeros((lb, ns, ml_box), cb.dtype).at[:, :, il_k].add(cb)
                        return _eval_u(_fin_u(plan_ul(box.reshape(lb, ns, l_sh[0], l_sh[1], l_sh[2]))), lb, ir_i, q_probe, crc)

                    o = lax.map(one_block, cl.reshape(nlb, lb, ns, ng))
                    return jnp.moveaxis(o, 0, 2).reshape(nbt, pb, nl_pad, nb)[:, :, :nl]

                out_pairs = lax.map(_one_pair, (p_kp_slot, p_q, p_k, ar_p)).reshape(np_loc_f, nbt * pb, nl, nb)[:, :n_p]

            out_z = jnp.concatenate([out_pairs, jnp.zeros((1, n_p, nl, nb), out_pairs.dtype)], axis=0)
            send_buf = out_z[send_idx_l]                            # (n_dev, max_send, n_p, nl, nb)
            recv_buf = lax.all_to_all(send_buf, axes, split_axis=0, concat_axis=0, tiled=False)
            recv_flat_arr = recv_buf.reshape(n_dev * max_send, n_p, nl, nb)
            recv_masked = jnp.where(recv_valid_l[:, None, None, None], recv_flat_arr, 0.0)
            dst_grid = jnp.zeros((nq_loc_f * (n_k + 1), n_p, nl, nb), out_pairs.dtype).at[recv_flat_l].add(recv_masked)
            dst_q_k = dst_grid.reshape(nq_loc_f, n_k + 1, n_p, nl, nb)[:, :n_k]
            return jnp.transpose(dst_q_k, (0, 2, 1, 3, 4))          # (nq_loc, n_p, n_k, nl, nb)

        kp_in = (kps, kinv, i_r, cr_arg) if dev_cr else (kps, kinv, i_r)

        if hoist_ul_blk:
            # 2a. Hoist left-window IFFTs one block at a time OUTSIDE (kp, q):
            # every left band is 3D-IFFT'd once (on nk_ibz parents when IBZ active) instead of nq*nk times.
            cl_pad = (jnp.pad(cl_arg, ((0, 0), (0, nl_pad - nl), (0, 0), (0, 0)))
                      if nl_pad > nl else cl_arg)

            def one_blk(b):
                cl_b = lax.dynamic_slice_in_dim(cl_pad, b * lb, lb, axis=1)

                def _make_ub_k(ka):
                    cb_k, il_k = ka
                    box = jnp.zeros((lb, ns, ml_box), cb_k.dtype).at[:, :, il_k].add(cb_k)
                    return plan_ul(box.reshape(lb, ns, l_sh[0], l_sh[1], l_sh[2]))

                if n_dev > 1:
                    ub_loc = lax.map(_make_ub_k, (cl_b, i_l))
                    u_b_all = lax.all_gather(ub_loc, axes, axis=0, tiled=True)[:nk_l_eff]
                else:
                    u_b_all = lax.map(_make_ub_k, (cl_b[:nk_l_eff], i_l[:nk_l_eff]))

                def one_kp_blk(a):
                    if dev_cr:
                        kp, ks, ir, cr = a
                    else:
                        kp, ks, ir = a
                        cr = io_callback(fetch_r, sds_r, kp, ordered=False)
                    crc = jnp.conj(cr.reshape(nb, ns * ng))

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
                    box = jnp.zeros((nl, ns, ml_box), cl_k.dtype).at[:, :, il_k].add(cl_k)
                    return plan_ul(box.reshape(nl, ns, l_sh[0], l_sh[1], l_sh[2]))

                if n_dev > 1:
                    ul_loc = lax.map(_make_ul_k, (cl_arg, i_l))
                    u_l_all = lax.all_gather(ul_loc, axes, axis=0, tiled=True)[:nk_l_eff]
                else:
                    u_l_all = lax.map(_make_ul_k, (cl_arg[:nk_l_eff], i_l[:nk_l_eff]))
            else:
                u_l_all = None

            def one_kp(a):
                if dev_cr:
                    kp, ks, ir, cr = a
                else:
                    kp, ks, ir = a
                    cr = io_callback(fetch_r, sds_r, kp, ordered=False)
                crc = jnp.conj(cr.reshape(nb, ns * ng))             # (nb, ns*ng), no transpose copy

                def one_q(q_args):
                    k_l, ir_j, q_probe = q_args
                    if hoist_ul:
                        return _eval_u(_get_u_for_k(u_l_all, k_l), nl, ir_j, q_probe, crc)

                    if ibz_ul is not None:
                        k_to_ibz, k_to_uniq, pb_u, d_spin, is_trs, kg0_k, s_ph, is_id_k = ibz_ul
                        p_slot = k_to_ibz[k_l]
                        cl = cl_arg[p_slot] if dev_cl else io_callback(fetch_l1, sds_l1, k_l, ordered=False)
                        il_k = i_l[p_slot]
                    else:
                        cl = cl_arg[k_l] if dev_cl else io_callback(fetch_l1, sds_l1, k_l, ordered=False)
                        il_k = i_l[k_l]

                    def _fin_u(u_raw):
                        if ibz_ul is None or (not dev_cl):
                            return u_raw
                        return _unfold_ul_one(
                            u_raw, pb_u[k_to_uniq[k_l]], d_spin[k_l], is_trs[k_l],
                            kg0_k[k_l], s_ph[k_l], is_id_k[k_l], n1, n2, n3)

                    if nlb == 1:
                        box = jnp.zeros((nl, ns, ml_box), cl.dtype).at[:, :, il_k].add(cl)
                        u_j = _fin_u(plan_ul(box.reshape(nl, ns, l_sh[0], l_sh[1], l_sh[2])))
                        return _eval_u(u_j, nl, ir_j, q_probe, crc)

                    if nl_pad > nl:                                 # zero bands: zero couplings
                        cl = jnp.pad(cl, ((0, nl_pad - nl), (0, 0), (0, 0)))

                    def one_block(cb):
                        box = jnp.zeros((lb, ns, ml_box), cb.dtype).at[:, :, il_k].add(cb)
                        u_b = _fin_u(plan_ul(box.reshape(lb, ns, l_sh[0], l_sh[1], l_sh[2])))
                        return _eval_u(u_b, lb, ir_j, q_probe, crc)  # (nbt, pb, lb, nb)

                    o = lax.map(one_block, cl.reshape(nlb, lb, ns, ng))  # (nlb, nbt, pb, lb, nb)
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
    if flat_meta is not None and has_ibz_ul:
        in_specs = (sh, sh, sh, sh, rep, rep, il_spec, cr_spec, cl_spec, (rep,) * 8, (sh,) * 7)
        f = jax.jit(shard_map(
            lambda kps, kinv, ir, kql, xi, is_, il, cr, cl, iu, fi: _run_body(kps, kinv, ir, kql, xi, is_, il, cr, cl, iu, fi),
            mesh=mesh, in_specs=in_specs, out_specs=sh, check_vma=False))
    elif flat_meta is not None:
        in_specs = (sh, sh, sh, sh, rep, rep, il_spec, cr_spec, cl_spec, (sh,) * 7)
        f = jax.jit(shard_map(
            lambda kps, kinv, ir, kql, xi, is_, il, cr, cl, fi: _run_body(kps, kinv, ir, kql, xi, is_, il, cr, cl, None, fi),
            mesh=mesh, in_specs=in_specs, out_specs=sh, check_vma=False))
    elif has_ibz_ul:
        in_specs = (sh, sh, sh, sh, rep, rep, il_spec, cr_spec, cl_spec, (rep,) * 8)
        f = jax.jit(shard_map(
            lambda kps, kinv, ir, kql, xi, is_, il, cr, cl, iu: _run_body(kps, kinv, ir, kql, xi, is_, il, cr, cl, iu, None),
            mesh=mesh, in_specs=in_specs, out_specs=sh, check_vma=False))
    else:
        in_specs = (sh, sh, sh, sh, rep, rep, il_spec, cr_spec, cl_spec)
        f = jax.jit(shard_map(
            lambda kps, kinv, ir, kql, xi, is_, il, cr, cl: _run_body(kps, kinv, ir, kql, xi, is_, il, cr, cl, None, None),
            mesh=mesh, in_specs=in_specs, out_specs=sh, check_vma=False))
    _KERNEL[key] = (read_psi_G, f)
    return f


def project_probes(problem, qpts, probe_miller, xi, *, fft_grid, mesh, batch=None):
    """Couplings ``c (n_q, P, n_k, L, B) complex128`` of the probes ``xi (n_q, P, n_g)`` (Eq. 6).

    ``c[q, p, k, m, n] = (1 / N_r) sum_r psi_mk(r) conj(psi_n,k+q(r)) w_p(r)``,
    ``w_p(r) = sum_G xi[q, p, G] exp(2 pi i (q + G) . r)``, evaluated on the exact ``3h + |g0| + 1``
    alias-free box via GWJAX's :class:`common.fourier_plan.LocalFourierPlan` (cuBLASDx-aligned axis
    order, tight G-sphere supports, IBZ-parent ``u_l`` pullback, and balanced flat ``(kp, q)`` sharding).
    Sharded on q over all mesh axes when the device count divides ``n_q``, else replicated; never gathered to host.
    """
    left = tuple(int(a) for a in problem.left)
    right = tuple(int(a) for a in problem.right)
    n_dev = int(mesh.devices.size)
    budget = _rank_hbm_budget_bytes(mesh)
    n_k, n_g_sph = np.asarray(problem.live, bool).shape
    nq, n_p, ng = xi.shape
    n_band, n_s = _psi_shape_cached(problem)[:2]
    nl = left[1] - left[0]
    nk_pad = -(-n_k // n_dev) * n_dev
    nq_pad = -(-nq // n_dev) * n_dev

    (grid, dev_cr, dev_cl, hoist_ul_raw, supports, nk_l,
     l_k_sh, l_k_rep, l_k_sh_d, ibz_ul_dev, flat_pack,
     kps, kps_d, kinv_d, ar_d, kq_d, is_d, il_sh, il_rep) = _get_probe_tables_dev(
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
    xi_d = device_put_process_local(xi_b.reshape(nq, nbt, pb, ng), rep)
    l_k_use = (l_k_sh if (shard_cl and n_dev > 1) else l_k_rep) if ibz_ul_dev is not None else None
    cr_kps, cr_kps_d = (flat_pack[1], flat_pack[2]) if flat_pack is not None else (kps, kps_d)
    cr_arg, cl_arg = _get_probe_c_dev(
        problem, mesh, cr_kps, cr_kps_d, n_k, nk_pad, left, right, n_s, n_g_sph, dev_cr, shard_cl, dev_cl,
        l_k_idx=l_k_use, l_k_idx_d=l_k_sh_d)

    has_ibz_ul = ibz_ul_dev is not None
    flat_meta = flat_pack[0] if flat_pack is not None else None
    flat_dev = flat_pack[3] if flat_pack is not None else None
    f = _kernel(problem.read_psi_G, mesh, grid, (n_k, n_band, n_s, n_g_sph), left, right,
                nq, nq_pad, nbt, pb, n_p, lb, nlb, hoist_w, hoist_ul, dev_cr, dev_cl,
                hoist_ul_blk=hoist_ul_blk, supports=supports, nk_l=nk_l, has_ibz_ul=has_ibz_ul,
                flat_meta=flat_meta)
    if flat_dev is not None and has_ibz_ul:
        c_pad = f(kps_d, kinv_d, ar_d, kq_d, xi_d, is_d, il_arg, cr_arg, cl_arg, ibz_ul_dev, flat_dev)
    elif flat_dev is not None:
        c_pad = f(kps_d, kinv_d, ar_d, kq_d, xi_d, is_d, il_arg, cr_arg, cl_arg, flat_dev)
    elif has_ibz_ul:
        c_pad = f(kps_d, kinv_d, ar_d, kq_d, xi_d, is_d, il_arg, cr_arg, cl_arg, ibz_ul_dev)
    else:
        c_pad = f(kps_d, kinv_d, ar_d, kq_d, xi_d, is_d, il_arg, cr_arg, cl_arg)
    if nq_pad == nq:
        return c_pad
    slice_key = (mesh, int(nq))
    if slice_key not in _SLICE_Q_CACHE:
        _SLICE_Q_CACHE[slice_key] = jax.jit(lambda a: a[:nq], out_shardings=rep)
    return _SLICE_Q_CACHE[slice_key](c_pad)
