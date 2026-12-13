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

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax, shard_map
from jax.experimental import io_callback
from jax.sharding import NamedSharding, PartitionSpec

from common.collectives import device_put_process_local
from common.fourier_plan import LocalFourierPlan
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


def release_probe_caches() -> None:
    """Release all module-level probe projection GPU caches and compiled kernels."""
    _KERNEL.clear()
    _PROBE_C_CACHE.clear()
    _PROBE_TBL_CACHE.clear()
    _SLICE_Q_CACHE.clear()
    _SHARDED_PROBE_CACHE.clear()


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
    sh = NamedSharding(mesh, sh_spec)
    rep = NamedSharding(mesh, rep_spec)
    dummy = device_put_process_local(np.zeros((1,), dtype=np.complex128), rep)

    if has_ibz_gpu:
        psi_spec = PartitionSpec(None, None, None, axes) if ibz_do_ng else rep_spec

        def _unfold_band_slice(b0: int, b1: int):
            def _body(psi_p_loc, p_loc, s_idx_loc, s_ph_loc, d_sp_loc, tr_loc):
                return lax.map(
                    lambda a: _unfold_g_one(
                        _fetch_ibz_parent_gpu(psi_p_loc, a[0], b0, b1, n_g_sph, ibz_do_ng, axes),
                        a[1], a[2], a[3], a[4]),
                    (p_loc, s_idx_loc, s_ph_loc, d_sp_loc, tr_loc),
                )

            return jax.jit(shard_map(
                _body, mesh=mesh, in_specs=(psi_spec,) + (sh_spec,) * 5, out_specs=sh_spec, check_vma=False,
            ))(ibz_psi_p, *ibz_g_dev)

        cr_arg = _unfold_band_slice(r0, r1) if dev_cr else dummy

        if hoist_ul and n_dev > 1:
            if use_ibz_l:
                nk_l_pad = -(-nk_l // n_dev) * n_dev
                l_pos_d = device_put_process_local(np.arange(nk_l_pad, dtype=np.int32) % nk_l, rep)
                if ibz_do_ng:
                    def _gather_par_sh(psi_p_loc, l_pos):
                        p_l = psi_p_loc[l_pos, l0:l1]
                        return lax.all_to_all(p_l, axes, split_axis=0, concat_axis=3, tiled=True)[..., :n_g_sph]

                    cl_arg = jax.jit(shard_map(
                        _gather_par_sh, mesh=mesh, in_specs=(psi_spec, rep_spec), out_specs=sh_spec, check_vma=False,
                    ))(ibz_psi_p, l_pos_d)
                else:
                    cl_arg = jax.jit(lambda a, i: a[i, l0:l1], out_shardings=sh)(ibz_psi_p, l_pos_d)
            elif dev_cr and r0 <= l0 and l1 <= r1:
                cl_arg = cr_arg if (l0 == r0 and l1 == r1) else jax.jit(
                    lambda a: a[:, l0 - r0:l1 - r0], out_shardings=sh)(cr_arg)
            else:
                cl_arg = _unfold_band_slice(l0, l1)
        elif dev_cl:
            if use_ibz_l:
                if ibz_do_ng:
                    def _gather_par_rep(psi_p_loc):
                        return lax.all_gather(psi_p_loc[:, l0:l1], axes, axis=3, tiled=True)[..., :n_g_sph]

                    cl_arg = jax.jit(shard_map(
                        _gather_par_rep, mesh=mesh, in_specs=(psi_spec,), out_specs=rep_spec, check_vma=False,
                    ))(ibz_psi_p)
                else:
                    cl_arg = jax.jit(lambda a: a[:, l0:l1], out_shardings=rep)(ibz_psi_p)
            elif dev_cr and r0 <= l0 and l1 <= r1:
                cl_arg = jax.jit(lambda a: a[:nk, l0 - r0:l1 - r0], out_shardings=rep)(cr_arg)
            else:
                cl_arg = jax.jit(lambda a: a[:nk], out_shardings=rep)(_unfold_band_slice(l0, l1))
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
                cr_arg = psi_k if (r0 == 0 and r1 == n_band) else jax.jit(
                    lambda a: a[:, r0:r1], out_shardings=sh)(psi_k)
            elif psi_rep is not None:
                if kpad == 0:
                    cr_arg = (psi_rep if (n_dev == 1 and r0 == 0 and r1 == n_band)
                              else jax.jit(lambda a: a[:, r0:r1], out_shardings=sh)(psi_rep))
                else:
                    cr_arg = jax.jit(
                        lambda a: jnp.pad(a[:, r0:r1], ((0, kpad), (0, 0), (0, 0), (0, 0))),
                        out_shardings=sh)(psi_rep)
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
                cl_arg = cr_arg if (l0 == r0 and l1 == r1) else jax.jit(
                    lambda a: a[:, l0 - r0:l1 - r0], out_shardings=sh)(cr_arg)
            elif psi_k is not None:
                cl_arg = psi_k if (l0 == 0 and l1 == n_band) else jax.jit(
                    lambda a: a[:, l0:l1], out_shardings=sh)(psi_k)
            elif psi_rep is not None:
                if kpad == 0:
                    cl_arg = jax.jit(lambda a: a[:, l0:l1], out_shardings=sh)(psi_rep)
                else:
                    cl_arg = jax.jit(
                        lambda a: jnp.pad(a[:, l0:l1], ((0, kpad), (0, 0), (0, 0), (0, 0))),
                        out_shardings=sh)(psi_rep)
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
                cl_arg = psi_rep if (l0 == 0 and l1 == n_band) else jax.jit(
                    lambda a: a[:, l0:l1], out_shardings=rep)(psi_rep)
            elif psi_k is not None:
                cl_arg = jax.jit(lambda a: a[:nk, l0:l1], out_shardings=rep)(psi_k)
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
        a_l = _flat_compact(miller[parent_k], grid, l_sups, mask=live[parent_k])
    else:
        l_sups = _axis_supports(miller, live, grid)
        a_l = _flat_compact(miller, grid, l_sups, mask=live)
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
                wb = jnp.zeros((pb, mw), u_blk.dtype).at[:, i_s].add(xi_jb)
                w = plan_w(wb.reshape(pb, w_sh[0], w_sh[1], w_sh[2]))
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
                    box = jnp.zeros((lb, ns, ml_box), cb_k.dtype).at[:, :, il_k].add(cb_k)
                    return plan_ul(box.reshape(lb, ns, l_sh[0], l_sh[1], l_sh[2]))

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
                        box = jnp.zeros((nl, ns, ml_box), cl.dtype).at[:, :, il_k].add(cl)
                        return _eval_u(_fin_u(plan_ul(box.reshape(nl, ns, l_sh[0], l_sh[1], l_sh[2]))), nl, ir_j, q_probe, crc)

                    if nl_pad > nl:
                        cl = jnp.pad(cl, ((0, nl_pad - nl), (0, 0), (0, 0)))

                    def one_block(cb):
                        box = jnp.zeros((lb, ns, ml_box), cb.dtype).at[:, :, il_k].add(cb)
                        return _eval_u(_fin_u(plan_ul(box.reshape(lb, ns, l_sh[0], l_sh[1], l_sh[2]))), lb, ir_j, q_probe, crc)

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


def _sharded_probe_kernels(mesh, grid, supports, ns: int, ng: int, lb_loc: int, pb: int, nbt: int,
                           n_p: int, nr_loc: int, nr: int):
    """Compiled constant-shape lockstep ``shard_map`` kernels for :func:`project_probes_sharded`."""
    w_sups, l_sups, r_sups = supports
    sup_key = tuple(tuple(a.tobytes() for a in s) for s in (w_sups, l_sups, r_sups))
    key = (mesh, tuple(int(x) for x in grid), sup_key, int(ns), int(ng), int(lb_loc),
           int(pb), int(nbt), int(n_p), int(nr_loc), int(nr))
    hit = _SHARDED_PROBE_CACHE.get(key)
    if hit is not None:
        return hit
    if len(_SHARDED_PROBE_CACHE) >= 8:
        _SHARDED_PROBE_CACHE.clear()

    axes = tuple(mesh.axis_names)
    n_dev = int(mesh.devices.size)
    m_r = int(np.prod(grid))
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

    sh_sp, rep_sp = PartitionSpec(axes), PartitionSpec()

    def _make_w_q(xi_q, i_s):
        # xi_q: (nbt, pb, ng_p) -> w_q: (nbt, pb, n1, n2, n3)
        def one_b(xb):
            wb = jnp.zeros((pb, mw), xb.dtype).at[:, i_s].add(xb)
            return plan_w(wb.reshape(pb, w_sh[0], w_sh[1], w_sh[2]))
        return lax.map(one_b, xi_q) if nbt > 1 else one_b(xi_q[0])[None]

    def _make_ul(cl_loc, il_k):
        # cl_loc: (lb_loc, ns, ng) -> u_l: (lb_loc, ns, n1, n2, n3)
        box = jnp.zeros((lb_loc, ns, ml_box), cl_loc.dtype).at[:, :, il_k].add(cl_loc)
        return plan_ul(box.reshape(lb_loc, ns, l_sh[0], l_sh[1], l_sh[2]))

    def _project_one_q(u_l, w_q, ir_j, crc_loc):
        # u_l: (lb_loc, ns, n1, n2, n3) [sharded by lb], w_q: (nbt, pb, n1, n2, n3) [rep],
        # ir_j: (ng,) [rep], crc_loc: (nr_loc, ns*ng) [sharded by nr]
        # -> returns (n_p, lb_loc*n_dev, nr) replicated!
        def one_b(w_b):
            f = plan_r(w_b[:, None, None] * u_l[None]).reshape(pb * lb_loc, ns, mr_out)
            t_g_loc = jnp.take(f, ir_j, axis=-1, mode="clip").reshape(pb, lb_loc, ns * ng)
            t_g_all = lax.all_gather(t_g_loc, axes, axis=1, tiled=True) if n_dev > 1 else t_g_loc
            c_loc = m_r * lax.dot_general(t_g_all, crc_loc, (((2,), (1,)), ((), ())))
            return lax.all_gather(c_loc, axes, axis=2, tiled=True) if n_dev > 1 else c_loc

        out = lax.map(one_b, w_q) if nbt > 1 else one_b(w_q[0])[None]
        return out.reshape(nbt * pb, lb_loc * n_dev, nr_loc * n_dev)[:n_p, :, :nr]

    fns = (
        jax.jit(shard_map(_make_w_q, mesh=mesh, in_specs=(rep_sp, rep_sp), out_specs=rep_sp, check_vma=False)),
        jax.jit(shard_map(_make_ul, mesh=mesh, in_specs=(sh_sp, rep_sp), out_specs=sh_sp, check_vma=False)),
        jax.jit(shard_map(_project_one_q, mesh=mesh, in_specs=(sh_sp, rep_sp, rep_sp, sh_sp),
                          out_specs=rep_sp, check_vma=False)),
    )
    _SHARDED_PROBE_CACHE[key] = fns
    return fns


def _update_c_q_mesh(mesh, m_real: int):
    """Lockstep donated ``shard_map`` slice update into ``c_pad (nq_pad, n_p, n_k, nl, nr)`` sharded ``P(axes, ...)``.

    Every rank enters this jit in lockstep with identical shapes (zero cross-rank compile-agreement
    deadlock and zero D2H/H2D bounce of ``c_blk``); only the owning rank writes ``c_blk[:, :m_real, :]``.
    """
    key = ("upd_c_q_mesh", mesh, int(m_real))
    hit = _SHARDED_PROBE_CACHE.get(key)
    if hit is not None:
        return hit
    axes = tuple(mesh.axis_names)
    by_q = PartitionSpec(axes)
    rep_sp = PartitionSpec()
    m_i = int(m_real)

    def _refine_update_c_q_mesh(c_loc, c_blk, q_idx, k_idx, m0_idx):
        nq_loc = c_loc.shape[0]
        rank = jnp.int32(0)
        for ax in axes:
            rank = rank * jnp.int32(int(mesh.shape[ax])) + lax.axis_index(ax)
        q0 = rank * nq_loc
        is_owner = (q_idx >= q0) & (q_idx < q0 + nq_loc)
        z0 = jnp.int32(0)
        qi = jnp.where(is_owner, q_idx - q0, z0)
        blk = c_blk[:, :m_i, :][None, :, None, :, :]
        cur = lax.dynamic_slice(c_loc, (qi, z0, k_idx, m0_idx, z0), (1, blk.shape[1], 1, m_i, blk.shape[4]))
        upd = jnp.where(is_owner, blk, cur)
        return lax.dynamic_update_slice(c_loc, upd, (qi, z0, k_idx, m0_idx, z0))

    fn = jax.jit(
        shard_map(
            _refine_update_c_q_mesh, mesh=mesh,
            in_specs=(by_q, rep_sp, rep_sp, rep_sp, rep_sp),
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
        sh_by_ax = NamedSharding(mesh, PartitionSpec(tuple(mesh.axis_names)))

        def _refine_alloc_c_pad():
            return jnp.zeros(shape_c, dtype=jnp.complex128)

        hit = jax.jit(_refine_alloc_c_pad, out_shardings=sh_by_ax)
        _SHARDED_PROBE_CACHE[key] = hit
    return hit()


def project_probes_sharded(problem, qpts, probe_miller, xi, *, fft_grid, mesh, keep_padded: bool = False,
                           card_bytes: float | None = None):
    """Lockstep, zero-``io_callback``, row-sharded probe projection for :class:`ShardedCarriedBands` (closes P0-4).

    Eliminates every per-rank collective mismatch and PJRT > 512 MiB staging spike on 1+ TB WFN runs:
    * All ``P`` GPUs compute ``plan_ul`` and ``plan_r`` in parallel across left-band blocks ``lb_tot = lb_loc * P``;
    * Right bands stay row-sharded ``nr_loc = ceil(nr / P)`` per GPU (e.g. ``52`` bands = ``603 MB`` on 80 Ry MoS2);
    * All host gathers and H2D transfers stay strictly ``<= 256 MiB``;
    * Output is assembled directly on the owning ``by_q`` devices via donated in-place slice updates.
    """
    from jax.sharding import SingleDeviceSharding
    from .refine_sketch import apply_trs_G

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

    kinv, g0 = _umklapp(kpts, qpts, kq)
    grid = _alias_free_box(miller, live, pm, kinv, g0, fft_grid)
    ar_g = miller[None] - g0[:, :, None, :]
    ar_mask = np.broadcast_to(live[None], (nq, n_k, n_g_sph))
    w_sups = _axis_supports(pm, None, grid)
    l_sups = _axis_supports(miller, live, grid)
    r_sups = _axis_supports(ar_g, ar_mask, grid)
    i_s_h = _flat_compact(pm, grid, w_sups)
    a_l_h = _flat_compact(miller, grid, l_sups, mask=live)          # (nk, n_G)
    a_r_h = _flat_compact(ar_g, grid, r_sups, mask=ar_mask)         # (nq, nk, n_G)
    m_r = int(np.prod(grid))

    nr_pad = -(-nr // n_dev) * n_dev
    nr_loc = nr_pad // n_dev
    # Choose lb_loc so u_l (lb_loc * ns * m_r * 16) <= min(512 MiB, 0.08*budget) and lb_tot * ns * ng * 16 <= 256 MiB
    lb_by_grid = max(1, int(min(512 << 20, 0.08 * budget) // max(1, n_s * m_r * 16)))
    lb_by_g = max(1, int((256 << 20) // max(1, n_dev * n_s * n_g_sph * 16)))
    lb_loc = max(1, min(-(-nl // n_dev), lb_by_grid, lb_by_g))
    lb_tot = lb_loc * n_dev
    # Choose probe batch pb so t_g_all (pb * lb_tot * ns * ng * 16 <= 256 MiB) and plan_r box <= min(1.5 GiB, 0.12*budget)
    pb_by_tg = max(1, int((256 << 20) // max(1, lb_tot * n_s * n_g_sph * 16)))
    pb_by_fft = max(1, int(min(1536 << 20, 0.12 * budget) // max(1, lb_loc * n_s * m_r * 16)))
    pb_cap = max(1, min(n_p, pb_by_tg, pb_by_fft))
    nbt = -(-n_p // pb_cap)
    pb = -(-n_p // nbt)

    make_w_fn, make_ul_fn, proj_q_fn = _sharded_probe_kernels(
        mesh, grid, (w_sups, l_sups, r_sups), n_s, n_g_sph, lb_loc, pb, nbt, n_p, nr_loc, nr)

    sh_by_ax = NamedSharding(mesh, PartitionSpec(axes))
    rep = NamedSharding(mesh, PartitionSpec())
    i_s_d = device_put_process_local(np.ascontiguousarray(i_s_h), rep)
    xi_b = np.zeros((nq, nbt * pb, ng_p), dtype=np.complex128)
    xi_b[:, :n_p] = xi
    xi_b = xi_b.reshape(nq, nbt, pb, ng_p)

    # Hoist all w_q on GPU if total <= 0.18 * budget (e.g. 5*8*239 MB = 9.5 GB <= 12 GB on MoS2), else build per q
    hoist_w_all = (nq * nbt * pb * m_r * 16) <= int(0.18 * budget)
    w_q_list = []
    if hoist_w_all:
        for q in range(nq):
            xi_qd = device_put_process_local(np.ascontiguousarray(xi_b[q]), rep)
            w_q_list.append(make_w_fn(xi_qd, i_s_d))
            xi_qd.delete()

    # Pre-stage conj(cr_loc) sharded P(axes) across right bands for all kp if total <= 0.20 * budget (5.4 GB on MoS2!)
    flat_devs = list(mesh.devices.flat)
    local_devs = [(i, d) for i, d in enumerate(flat_devs) if d.process_index == jax.process_index()]

    def _stage_crc_kp(kp: int):
        sl_kp = int(slot_of_k[kp])
        is_c = bool(is_conj_of_k[kp])
        k_par = int(k_par_of_k[kp])
        b_step = max(1, min(nr, int((256 << 20) // max(1, n_s * n_g_sph * 16))))
        # Allocate only each local device's nr_loc rows on host (<= 603 MB on MoS2!)
        dev_bufs = {oi: np.zeros((nr_loc, n_s * n_g_sph), dtype=np.complex128) for oi, _ in local_devs}
        for b0 in range(0, nr, b_step):
            b1 = min(nr, b0 + b_step)
            chunk = carried.gather_rows_lockstep(sl_kp, row_off + r0 + b0, row_off + r0 + b1)
            for oi, _ in local_devs:
                lo_d, hi_d = oi * nr_loc, min(nr, (oi + 1) * nr_loc)
                ov0, ov1 = max(b0, lo_d), min(b1, hi_d)
                if ov0 < ov1:
                    sub = chunk[ov0 - b0:ov1 - b0]
                    if is_c:
                        sub = apply_trs_G(sub, miller[k_par], live[k_par], kpts[k_par],
                                          miller[kp], live[kp], kpts[kp])
                    sub = np.where(live[kp][None, None, :], sub, 0.0)
                    dev_bufs[oi][ov0 - lo_d:ov1 - lo_d] = np.conj(sub.reshape(ov1 - ov0, n_s * n_g_sph))
            del chunk
        # Stage each local device's nr_loc buffer onto GPU in <= 256 MiB slices via donated updates
        shards = []
        r_stage = max(1, min(nr_loc, int((256 << 20) // max(1, n_s * n_g_sph * 16))))
        for oi, dev in local_devs:
            sd = SingleDeviceSharding(dev)
            buf = dev_bufs.pop(oi)
            with jax.default_device(dev):
                if r_stage >= nr_loc:
                    shards.append(device_put_process_local(np.ascontiguousarray(buf), sd))
                else:
                    parts = [device_put_process_local(np.ascontiguousarray(buf[i0:min(nr_loc, i0 + r_stage)]), sd)
                             for i0 in range(0, nr_loc, r_stage)]
                    shards.append(jnp.concatenate(parts, axis=0))
                    for _p in parts:
                        _p.delete()
            del buf
        return jax.make_array_from_single_device_arrays((nr_pad, n_s * n_g_sph), sh_by_ax, shards)

    hoist_cr_all = (n_k * nr_loc * n_s * n_g_sph * 16) <= int(0.20 * budget)
    cr_all = [_stage_crc_kp(kp) for kp in range(n_k)] if hoist_cr_all else None

    # Pre-allocate output directly in by_q sharding (nq_pad, n_p, n_k, nl, nr) in lockstep across all ranks!
    shape_c = (nq_pad, n_p, n_k, nl, nr)
    c_pad = _zeros_c_pad_mesh(mesh, shape_c)

    def _stage_cl_block(k_l: int, m0: int, m1: int):
        sl_kl = int(slot_of_k[k_l])
        is_c = bool(is_conj_of_k[k_l])
        k_par = int(k_par_of_k[k_l])
        chunk = carried.gather_rows_lockstep(sl_kl, row_off + l0 + m0, row_off + l0 + m1)
        m_real = m1 - m0
        shards = []
        for oi, dev in local_devs:
            lo_d, hi_d = oi * lb_loc, min(m_real, (oi + 1) * lb_loc)
            buf = np.zeros((lb_loc, n_s, n_g_sph), dtype=np.complex128)
            if lo_d < hi_d:
                sub = chunk[lo_d:hi_d]
                if is_c:
                    sub = apply_trs_G(sub, miller[k_par], live[k_par], kpts[k_par],
                                      miller[k_l], live[k_l], kpts[k_l])
                buf[:hi_d - lo_d] = np.where(live[k_l][None, None, :], sub, 0.0)
            shards.append(device_put_process_local(np.ascontiguousarray(buf), SingleDeviceSharding(dev)))
        del chunk
        return jax.make_array_from_single_device_arrays((lb_tot, n_s, n_g_sph), sh_by_ax, shards)

    if hoist_cr_all:
        # Optimal order: outer k_l (nk iters) -> m0 (ceil(nl/lb_tot) iters) -> q (nq iters):
        # gathers each left band and computes plan_ul ONLY ONCE across all q!
        for k_l in range(n_k):
            il_kd = device_put_process_local(np.ascontiguousarray(a_l_h[k_l]), rep)
            for m0 in range(0, nl, lb_tot):
                m1 = min(nl, m0 + lb_tot)
                m_real = m1 - m0
                cl_d = _stage_cl_block(k_l, m0, m1)
                u_l = make_ul_fn(cl_d, il_kd)
                cl_d.delete()
                for q in range(nq):
                    kp = int(kq[q, k_l])
                    ir_qd = device_put_process_local(np.ascontiguousarray(a_r_h[q, kp]), rep)
                    if hoist_w_all:
                        w_q = w_q_list[q]
                        c_blk = proj_q_fn(u_l, w_q, ir_qd, cr_all[kp])
                    else:
                        xi_qd = device_put_process_local(np.ascontiguousarray(xi_b[q]), rep)
                        w_q = make_w_fn(xi_qd, i_s_d)
                        xi_qd.delete()
                        c_blk = proj_q_fn(u_l, w_q, ir_qd, cr_all[kp])
                        w_q.delete()
                    ir_qd.delete()
                    upd_fn = _update_c_q_mesh(mesh, m_real)
                    c_pad = upd_fn(
                        c_pad, c_blk,
                        device_put_process_local(np.int32(q), rep),
                        device_put_process_local(np.int32(k_l), rep),
                        device_put_process_local(np.int32(m0), rep),
                    )
                    c_blk.delete()
                u_l.delete()
            il_kd.delete()
        for _cr in cr_all:
            _cr.delete()
    else:
        # Streaming fallback when all nk cr_loc exceed 20% budget: stream one kp at a time
        for kp in range(n_k):
            crc_kp = _stage_crc_kp(kp)
            for q in range(nq):
                k_l = int(kinv[q, kp])
                il_kd = device_put_process_local(np.ascontiguousarray(a_l_h[k_l]), rep)
                ir_qd = device_put_process_local(np.ascontiguousarray(a_r_h[q, kp]), rep)
                if hoist_w_all:
                    w_q = w_q_list[q]
                else:
                    xi_qd = device_put_process_local(np.ascontiguousarray(xi_b[q]), rep)
                    w_q = make_w_fn(xi_qd, i_s_d)
                    xi_qd.delete()
                for m0 in range(0, nl, lb_tot):
                    m1 = min(nl, m0 + lb_tot)
                    m_real = m1 - m0
                    cl_d = _stage_cl_block(k_l, m0, m1)
                    u_l = make_ul_fn(cl_d, il_kd)
                    cl_d.delete()
                    c_blk = proj_q_fn(u_l, w_q, ir_qd, crc_kp)
                    u_l.delete()
                    upd_fn = _update_c_q_mesh(mesh, m_real)
                    c_pad = upd_fn(
                        c_pad, c_blk,
                        device_put_process_local(np.int32(q), rep),
                        device_put_process_local(np.int32(k_l), rep),
                        device_put_process_local(np.int32(m0), rep),
                    )
                    c_blk.delete()
                if not hoist_w_all:
                    w_q.delete()
                il_kd.delete()
                ir_qd.delete()
            crc_kp.delete()

    for _w in w_q_list:
        _w.delete()
    i_s_d.delete()

    if nq_pad == nq or keep_padded:
        return c_pad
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
        _SLICE_Q_CACHE[slice_key] = jax.jit(lambda a: a[:nq], out_shardings=NamedSharding(mesh, out_spec))
    c_out = _SLICE_Q_CACHE[slice_key](c_pad)
    c_pad.delete()
    return c_out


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
    if nq_pad == nq or keep_padded:
        return c_pad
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
        _SLICE_Q_CACHE[slice_key] = jax.jit(lambda a: a[:nq], out_shardings=NamedSharding(mesh, out_spec))
    c_out = _SLICE_Q_CACHE[slice_key](c_pad)
    c_pad.delete()
    return c_out
