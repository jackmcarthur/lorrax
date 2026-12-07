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
from common.fft_helpers import local_fftn3, local_ifftn3
from .refine_objective import _psi_shape_cached, _rank_hbm_budget_bytes, _resident_psi_cached, k_minus_q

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
    """Smallest FFT-friendly box on which the projection is the continuous integral (no aliasing)."""
    miller = np.asarray(miller, np.int64)
    big = np.iinfo(np.int64).max
    lo = np.where(live[..., None], miller, big).min(axis=1)
    hi = np.where(live[..., None], miller, -big).max(axis=1)
    p_lo, p_hi = np.min(probe_miller, axis=0), np.max(probe_miller, axis=0)
    need = np.zeros(3, np.int64)
    for j in range(len(kinv)):
        d_hi = (hi - g0[j] - lo[kinv[j]]).max(axis=0)
        d_lo = (lo - g0[j] - hi[kinv[j]]).min(axis=0)
        need = np.maximum(need, np.maximum(p_hi, d_hi) - np.minimum(p_lo, d_lo) + 1)
    return tuple(int(min(int(n), _smooth(int(x)))) for n, x in zip(fft_grid, need))


# ── 1-slot cached device psi and index tables (Wave 11 Fix #4) ────────────────────────────────────────────────────
def _get_probe_c_dev(problem, mesh, kps, kps_d, nk: int, nk_pad: int, left, right, n_s: int, n_g_sph: int,
                     dev_cr: bool, hoist_ul: bool, dev_cl: bool):
    """1-slot cached device ``(cr_arg, cl_arg)`` reusing ``refine_objective._RESIDENT`` when already loaded."""
    read_psi_G = problem.read_psi_G
    axes = tuple(mesh.axis_names)
    n_dev = int(mesh.devices.size)
    (l0, l1), (r0, r1) = left, right
    nl, nb = l1 - l0, r1 - r0
    key = (id(read_psi_G), mesh, int(nk), int(nk_pad), left, right, bool(dev_cr), bool(hoist_ul), bool(dev_cl))
    hit = _PROBE_C_CACHE.get(key)
    if hit is not None and hit[0] is read_psi_G:
        return hit[1]

    sh = NamedSharding(mesh, PartitionSpec(axes))
    rep = NamedSharding(mesh, PartitionSpec())
    psi_rep = _resident_psi_cached(problem, mesh)

    if dev_cr:
        if psi_rep is not None:
            if nk_pad == nk:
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

    if hoist_ul and n_dev > 1:
        if dev_cr and r0 <= l0 and l1 <= r1:
            cl_arg = jax.jit(lambda a: a[:, l0 - r0:l1 - r0], out_shardings=sh)(cr_arg)
        elif psi_rep is not None:
            if nk_pad == nk:
                cl_arg = jax.jit(lambda a: a[:, l0:l1], out_shardings=sh)(psi_rep)
            else:
                kps_rep = device_put_process_local(kps, rep)
                cl_arg = jax.jit(lambda a, i: a[i, l0:l1], out_shardings=sh)(psi_rep, kps_rep)
        else:
            sds_l = jax.ShapeDtypeStruct((nl, n_s, n_g_sph), jnp.complex128)
            fetch_l = lambda k: np.asarray(read_psi_G(int(k))[l0:l1], np.complex128)

            def load_l_sh(k_loc):
                return lax.map(lambda k: io_callback(fetch_l, sds_l, k, ordered=False), k_loc)

            cl_arg = jax.jit(shard_map(
                load_l_sh, mesh=mesh, in_specs=(PartitionSpec(axes),), out_specs=PartitionSpec(axes),
                check_vma=False))(kps_d)
    elif dev_cl:
        if psi_rep is not None:
            cl_arg = jax.jit(lambda a: a[:, l0:l1], out_shardings=rep)(psi_rep)
        else:
            sds_l = jax.ShapeDtypeStruct((nl, n_s, n_g_sph), jnp.complex128)
            fetch_l = lambda k: np.asarray(read_psi_G(int(k))[l0:l1], np.complex128)

            def load_l_rep():
                return lax.map(lambda k: io_callback(fetch_l, sds_l, k, ordered=False),
                               jnp.arange(nk, dtype=jnp.int32))

            cl_arg = jax.jit(shard_map(
                load_l_rep, mesh=mesh, in_specs=(), out_specs=PartitionSpec(), check_vma=False))()
    else:
        cl_arg = device_put_process_local(np.zeros((1,), dtype=np.complex128), rep)

    _PROBE_C_CACHE.clear()                                          # 1-slot cache: release prior mesh immediately
    _PROBE_C_CACHE[key] = (read_psi_G, (cr_arg, cl_arg))
    return cr_arg, cl_arg


def _get_probe_tables_dev(problem, qpts, probe_miller, fft_grid, mesh, nk: int, nk_pad: int, nq: int, nq_pad: int,
                          left, right, n_s: int, n_g_sph: int, budget: int):
    """1-slot cached alias-free grid, hoisting flags, and device index tables for ``project_probes``."""
    refs = (problem.miller, problem.live, problem.kpts, problem.kq, qpts, probe_miller)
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
    m_r = int(np.prod(grid))
    nl, nb = left[1] - left[0], right[1] - right[0]

    cr_shard_bytes = (nk_pad // n_dev) * nb * n_s * n_g_sph * 16
    dev_cr = cr_shard_bytes <= int(_CR_DEV_HBM_FRACTION * budget)
    cl_bytes = nk * nl * n_s * n_g_sph * 16
    dev_cl = cl_bytes <= int(_CL_DEV_HBM_FRACTION * budget)
    ul_bytes = nk * nl * n_s * m_r * 16
    hoist_ul = dev_cl and (ul_bytes <= int(_UL_HOIST_HBM_FRACTION * budget))

    i_s = _flat(pm, grid)                                           # (n_g,)
    a_l = _flat(miller, grid)                                       # (nk, n_G)
    a_r = np.transpose(_flat(miller[None] - g0[:, :, None, :], grid), (1, 0, 2))  # (nk, nq, n_G)
    kps = np.arange(nk_pad, dtype=np.int32) % nk
    q_pad_idx = np.concatenate([np.arange(nq, dtype=np.int32), np.zeros(nq_pad - nq, dtype=np.int32)])
    kq_pad = np.asarray(problem.kq, np.int32)[q_pad_idx]            # (nq_pad, nk)

    sh = NamedSharding(mesh, PartitionSpec(axes))
    rep = NamedSharding(mesh, PartitionSpec())
    put_sh = lambda a: device_put_process_local(np.ascontiguousarray(a), sh)
    put_rep = lambda a: device_put_process_local(np.ascontiguousarray(a), rep)
    il_rep = put_rep(a_l)
    il_sh = put_sh(a_l[kps]) if (dev_cl and n_dev > 1) else il_rep
    entry = (
        grid, dev_cr, dev_cl, hoist_ul,
        kps, put_sh(kps), put_sh(kinv.T[kps]), put_sh(a_r[kps]),
        put_sh(kq_pad), put_rep(i_s), il_sh, il_rep,
    )
    _PROBE_TBL_CACHE.clear()                                        # 1-slot cache: bound HBM
    _PROBE_TBL_CACHE[key] = (refs, entry)
    return entry


# ── the sharded mesh program ─────────────────────────────────────────────────────────────────────────────────────────
def _kernel(read_psi_G, mesh, grid, shapes, left, right, nq: int, nq_pad: int, nbt: int, pb: int, n_p: int,
            lb: int, nlb: int, hoist_w: bool, hoist_ul: bool, dev_cr: bool, dev_cl: bool,
            hoist_ul_blk: bool = False):
    """Jitted ``shard_map`` computing ``c_pad (nq_pad, n_p, nk, L, B)`` sharded ``by_q`` via ``lax.all_to_all``.

    Loops strictly over the ``nq`` real q-points (zero wasted FFTs/GEMMs on ``nq_pad - nq`` dummy slots),
    padding ``out_loc`` to ``nq_pad`` along axis 1 right before ``lax.all_to_all``.  When ``nlb > 1``
    (:func:`_blocks`), left bands are streamed in ``nlb`` blocks of ``lb`` bands so large real-space boxes
    stay strictly within device HBM.
    """
    n_k, _, ns, ng = shapes
    (l0, l1), (r0, r1) = left, right
    nl, nb = l1 - l0, r1 - r0
    nl_pad = lb * nlb
    axes = tuple(mesh.axis_names)
    n_dev = int(mesh.devices.size)
    key = (id(read_psi_G), mesh, tuple(grid), tuple(shapes), tuple(left), tuple(right),
           int(nq), int(nq_pad), int(nbt), int(pb), int(n_p), int(lb), int(nlb),
           bool(hoist_w), bool(hoist_ul), bool(dev_cr), bool(dev_cl), bool(hoist_ul_blk))
    hit = _KERNEL.get(key)
    if hit is not None and hit[0] is read_psi_G:
        return hit[1]
    _KERNEL.clear()

    n1, n2, n3 = grid
    m_r = n1 * n2 * n3
    need_io_r = not dev_cr
    need_io_l = (not hoist_ul) and (not hoist_ul_blk) and (not dev_cl)
    sds_r = jax.ShapeDtypeStruct((nb, ns, ng), jnp.complex128) if need_io_r else None
    sds_l1 = jax.ShapeDtypeStruct((nl, ns, ng), jnp.complex128) if need_io_l else None
    fetch_r = (lambda kp: np.asarray(read_psi_G(int(kp))[r0:r1], np.complex128)) if need_io_r else None
    fetch_l1 = (lambda k: np.asarray(read_psi_G(int(k))[l0:l1], np.complex128)) if need_io_l else None

    def body(kps, kinv, i_r, kq_loc, xi, i_s, i_l, cr_arg, cl_arg):
        # 1. Hoist probe IFFTs w(q, ..., pb, n1, n2, n3) ONCE outside one_kp
        if hoist_w:
            if nbt == 1:
                def _make_w_q1(xi_q):
                    wb = jnp.zeros((pb, m_r), xi_q.dtype).at[:, i_s].add(xi_q)
                    return local_ifftn3(wb.reshape(pb, n1, n2, n3))

                w_all = lax.map(_make_w_q1, xi[:, 0])               # (nq, pb, n1, n2, n3)
            else:
                def _make_w_q(xi_q):
                    def _make_w_b(xi_b):
                        wb = jnp.zeros((pb, m_r), xi_b.dtype).at[:, i_s].add(xi_b)
                        return local_ifftn3(wb.reshape(pb, n1, n2, n3))

                    return lax.map(_make_w_b, xi_q)

                w_all = lax.map(_make_w_q, xi)                      # (nq, nbt, pb, n1, n2, n3)
        else:
            w_all = None

        def _eval_u(u_blk, n_blk: int, ir_j, q_probe, crc):
            if hoist_w:
                def one_batch_w(w_b):
                    f = local_fftn3(w_b[:, None, None] * u_blk[None]).reshape(pb * n_blk, ns, m_r)
                    t_g = jnp.take(f, ir_j, axis=-1, mode="clip").reshape(pb * n_blk, ns * ng)
                    out = lax.dot_general(t_g, crc, (((1,), (1,)), ((), ())))
                    return (m_r * out).reshape(pb, n_blk, nb)

                if nbt == 1:
                    return one_batch_w(q_probe)[None]
                return lax.map(one_batch_w, q_probe)

            def one_batch(xi_jb):
                wb = jnp.zeros((pb, m_r), u_blk.dtype).at[:, i_s].add(xi_jb)
                w = local_ifftn3(wb.reshape(pb, n1, n2, n3))
                f = local_fftn3(w[:, None, None] * u_blk[None]).reshape(pb * n_blk, ns, m_r)
                t_g = jnp.take(f, ir_j, axis=-1, mode="clip").reshape(pb * n_blk, ns * ng)
                out = lax.dot_general(t_g, crc, (((1,), (1,)), ((), ())))
                return (m_r * out).reshape(pb, n_blk, nb)

            if nbt == 1:
                return one_batch(q_probe[0])[None]
            return lax.map(one_batch, q_probe)

        kp_in = (kps, kinv, i_r, cr_arg) if dev_cr else (kps, kinv, i_r)
        probe_all = w_all if hoist_w else xi

        if hoist_ul_blk:
            # 2a. Hoist left-window IFFTs one block at a time OUTSIDE (kp, q):
            # every left band is 3D-IFFT'd once across all q instead of nq times.
            cl_pad = (jnp.pad(cl_arg, ((0, 0), (0, nl_pad - nl), (0, 0), (0, 0)))
                      if nl_pad > nl else cl_arg)

            def one_blk(b):
                cl_b = lax.dynamic_slice_in_dim(cl_pad, b * lb, lb, axis=1)

                def _make_ub_k(ka):
                    cb_k, il_k = ka
                    box = jnp.zeros((lb, ns, m_r), cb_k.dtype).at[:, :, il_k].add(cb_k)
                    return local_ifftn3(box.reshape(lb, ns, n1, n2, n3))

                if n_dev > 1:
                    ub_loc = lax.map(_make_ub_k, (cl_b, i_l))
                    u_b_all = lax.all_gather(ub_loc, axes, axis=0, tiled=True)[:n_k]
                else:
                    u_b_all = lax.map(_make_ub_k, (cl_b[:n_k], i_l[:n_k]))

                def one_kp_blk(a):
                    if dev_cr:
                        kp, ks, ir, cr = a
                    else:
                        kp, ks, ir = a
                        cr = io_callback(fetch_r, sds_r, kp, ordered=False)
                    crc = jnp.conj(cr.reshape(nb, ns * ng))

                    def one_q_blk(q_args):
                        k_l, ir_j, q_probe = q_args
                        return _eval_u(u_b_all[k_l], lb, ir_j, q_probe, crc)

                    return lax.map(one_q_blk, (ks, ir, probe_all))

                out_b = lax.map(one_kp_blk, kp_in)                  # (nk_loc, nq, nbt, pb, lb, nb)
                nk_loc = out_b.shape[0]
                return out_b.reshape(nk_loc, nq, nbt * pb, lb, nb)[:, :, :n_p]

            out_blks = lax.map(one_blk, jnp.arange(nlb, dtype=jnp.int32))  # (nlb, nk_loc, nq, n_p, lb, nb)
            nk_loc = out_blks.shape[1]
            out_loc = jnp.moveaxis(out_blks, 0, 3).reshape(nk_loc, nq, n_p, nl_pad, nb)[:, :, :, :nl]
        else:
            # 2b. Hoist full left-window IFFTs u_l(k, L, ns, n1, n2, n3) ONCE across all q, or stream
            if hoist_ul:
                def _make_ul_k(ka):
                    cl_k, il_k = ka
                    box = jnp.zeros((nl, ns, m_r), cl_k.dtype).at[:, :, il_k].add(cl_k)
                    return local_ifftn3(box.reshape(nl, ns, n1, n2, n3))

                if n_dev > 1:
                    ul_loc = lax.map(_make_ul_k, (cl_arg, i_l))
                    u_l_all = lax.all_gather(ul_loc, axes, axis=0, tiled=True)[:n_k]
                else:
                    u_l_all = lax.map(_make_ul_k, (cl_arg[:n_k], i_l[:n_k]))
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
                        return _eval_u(u_l_all[k_l], nl, ir_j, q_probe, crc)

                    cl = cl_arg[k_l] if dev_cl else io_callback(fetch_l1, sds_l1, k_l, ordered=False)
                    il_k = i_l[k_l]
                    if nlb == 1:
                        box = jnp.zeros((nl, ns, m_r), cl.dtype).at[:, :, il_k].add(cl)
                        u_j = local_ifftn3(box.reshape(nl, ns, n1, n2, n3))
                        return _eval_u(u_j, nl, ir_j, q_probe, crc)

                    if nl_pad > nl:                                 # zero bands: zero couplings
                        cl = jnp.pad(cl, ((0, nl_pad - nl), (0, 0), (0, 0)))

                    def one_block(cb):
                        box = jnp.zeros((lb, ns, m_r), cb.dtype).at[:, :, il_k].add(cb)
                        u_b = local_ifftn3(box.reshape(lb, ns, n1, n2, n3))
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
    in_specs = (sh, sh, sh, sh, rep, rep, il_spec, cr_spec, cl_spec)
    f = jax.jit(shard_map(body, mesh=mesh, in_specs=in_specs, out_specs=sh, check_vma=False))
    _KERNEL[key] = (read_psi_G, f)
    return f


def project_probes(problem, qpts, probe_miller, xi, *, fft_grid, mesh, batch=None):
    """Couplings ``c (n_q, P, n_k, L, B) complex128`` of the probes ``xi (n_q, P, n_g)`` (Eq. 6).

    ``c[q, p, k, m, n] = (1 / N_r) sum_r psi_mk(r) conj(psi_n,k+q(r)) w_p(r)``,
    ``w_p(r) = sum_G xi[q, p, G] exp(2 pi i (q + G) . r)``, evaluated on the alias-free box
    (``_alias_free_box``, at most ``fft_grid``).  Every FFT is ``common.fft_helpers.local_{i,}fftn3``
    inside ``shard_map``.  Sharded on q over all mesh axes when the device count divides ``n_q``,
    else replicated; never gathered to host.
    """
    left = tuple(int(a) for a in problem.left)
    right = tuple(int(a) for a in problem.right)
    axes = tuple(mesh.axis_names)
    n_dev = int(mesh.devices.size)
    budget = _rank_hbm_budget_bytes(mesh)
    n_k, n_g_sph = np.asarray(problem.live, bool).shape
    nq, n_p, ng = xi.shape
    n_band, n_s = _psi_shape_cached(problem)[:2]
    nl = left[1] - left[0]
    nk_pad = -(-n_k // n_dev) * n_dev
    nq_pad = -(-nq // n_dev) * n_dev

    (grid, dev_cr, dev_cl, hoist_ul_raw,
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
    if (not hoist_ul) and dev_cr and dev_cl and nq > 1 and n_p <= 8:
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
    xi_d = device_put_process_local(xi_b.reshape(nq, nbt, pb, ng), rep)
    cr_arg, cl_arg = _get_probe_c_dev(
        problem, mesh, kps, kps_d, n_k, nk_pad, left, right, n_s, n_g_sph, dev_cr, shard_cl, dev_cl)

    f = _kernel(problem.read_psi_G, mesh, grid, (n_k, n_band, n_s, n_g_sph), left, right,
                nq, nq_pad, nbt, pb, n_p, lb, nlb, hoist_w, hoist_ul, dev_cr, dev_cl,
                hoist_ul_blk=hoist_ul_blk)
    c_pad = f(kps_d, kinv_d, ar_d, kq_d, xi_d, is_d, il_arg, cr_arg, cl_arg)
    if nq_pad == nq:
        return c_pad
    slice_key = (mesh, int(nq))
    if slice_key not in _SLICE_Q_CACHE:
        _SLICE_Q_CACHE[slice_key] = jax.jit(lambda a: a[:nq], out_shardings=rep)
    return _SLICE_Q_CACHE[slice_key](c_pad)
