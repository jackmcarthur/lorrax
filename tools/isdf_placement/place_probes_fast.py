"""place_probes_fast: the probe projection of ``place_lib.Probes`` on the plane-wave sphere (speed campaign, lane P,
2026-12-03; Wave 7 hoisted-IFFT + mesh all_to_all upgrade, 2026-12-04).

Same probes, same draw order, same numbers (check: ``t21_probes_fast.py``, ``tests/test_kmeans_bfgs_opt.py``,
``tests/test_w7_bfgs_ibz_nufft.py``), without psi of the right window on the FFT grid and with a GEMM
n_r / N_G times smaller.

Wave 7 upgrades:
  1. Hoist ``w(q, p, r) = local_ifftn3(scatter(xi))`` OUT of ``one_kp`` (eliminates ``nk / P`` x redundant
     probe IFFTs!).
  2. Hoist ``u_l(k, r)`` across ``nq`` (sharded across devices + ``all_gather`` when multi-device) and pass
     ``c_l``/``c_r`` directly on device whenever within byte budget (eliminating ``nq`` x redundant left IFFTs
     and blocking host ``io_callback`` stalls, with clean byte-guarded fallback to ``io_callback``).
  3. Replace the single-GPU ``jax.device_put(out, jax.devices()[0])`` gather with a mesh ``lax.all_to_all``
     directly into ``by_q`` sharding (works cleanly across multi-GPU and multi-rank without GPU-0 OOM).

Public functions: ``exact_grid``, ``draw_xi``, ``project``, ``fast_probes``, ``q_stars``, ``rank_profile``.
"""
from __future__ import annotations

import time

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax, shard_map
from jax.experimental import io_callback
from jax.sharding import NamedSharding, PartitionSpec as PS

import place_fast as pf
import place_lib as pl
from place_fast import default_mesh
from place_lib import draw_xi
from common.fft_helpers import local_fftn3, local_ifftn3

_W_HOIST_HBM_FRACTION = 0.15
_UL_HOIST_HBM_FRACTION = 0.20
_CL_DEV_HBM_FRACTION = 0.10
_CR_DEV_HBM_FRACTION = 0.15


# ─────────────────────────────────────────────────────────────────────────────
# index tables (host, small)
# ─────────────────────────────────────────────────────────────────────────────
def _signed(flat, grid):
    """Flat C-order FFT-box index -> signed integer G (``np.fft.fftfreq`` layout).  (...,) -> (..., 3)."""
    n = np.asarray(grid, np.int64)
    flat = np.asarray(flat, np.int64)
    i = np.stack([flat // (n[1] * n[2]), (flat // n[2]) % n[1], flat % n[2]], axis=-1)
    return (i + n // 2) % n - n // 2


def _flat(g, grid):
    """Signed integer G (..., 3) -> flat C-order index of G mod grid, (...,) int32."""
    n = np.asarray(grid, np.int64)
    g = np.asarray(g, np.int64)
    return (((g[..., 0] % n[0]) * n[1] + (g[..., 1] % n[1])) * n[2] + (g[..., 2] % n[2])).astype(np.int32)


def _umklapp(ctx, qs):
    """``kinv[j, kp]`` = the k with ctx.kq[qs[j], k] = kp, and ``g0[j, kp]`` = k + q - kp (integers).  (nq, nk), (nq, nk, 3)."""
    kq = np.asarray(ctx.kq)[np.asarray(qs)]
    kinv = np.argsort(kq, axis=1)
    kp_of = np.take_along_axis(kq, kinv, axis=1)
    assert np.array_equal(kp_of, np.broadcast_to(np.arange(kq.shape[1]), kq.shape)), "k -> [k+q] is not a bijection"
    kpts = np.asarray(ctx.wfn.kpts, float)
    d = kpts[kinv] + np.asarray(ctx.qs, float)[np.asarray(qs)][:, None, :] - kpts[None, :, :]
    g0 = np.rint(d)
    assert np.abs(d - g0).max() < 1e-6, "k + q - [k+q] is not a reciprocal lattice vector"
    return kinv.astype(np.int32), g0.astype(np.int64)


def _smooth(n):
    """Smallest integer >= n with prime factors 2, 3, 5, 7 only."""
    while True:
        m = n
        for p in (2, 3, 5, 7):
            while m % p == 0:
                m //= p
        if m == 1:
            return n
        n += 1


def exact_grid(ctx, q_subset=None):
    """Smallest FFT-friendly grid on which Eq. (P1) equals the reference on the file's FFT grid.

    Returns ``(grid (3,) tuple, need (3,) tuple)``.
    """
    qs = list(range(len(ctx.qs))) if q_subset is None else [int(q) for q in q_subset]
    w = ctx.wfn
    g = np.asarray(ctx.store.g, np.int64)                                       # (nk, ngmax, 3), pads 0
    lo = np.array([g[ik, :w.ngk[ik]].min(axis=0) for ik in range(w.nk)])        # (nk, 3)
    hi = np.array([g[ik, :w.ngk[ik]].max(axis=0) for ik in range(w.nk)])
    kinv, g0 = _umklapp(ctx, qs)
    live = np.asarray(ctx.live)[qs] > 0
    gs = _signed(np.asarray(ctx.sph)[qs], ctx.grid)                             # (nq, ng, 3)
    need = np.zeros(3, np.int64)
    for j in range(len(qs)):
        p_lo, p_hi = gs[j][live[j]].min(axis=0), gs[j][live[j]].max(axis=0)
        d_hi = (hi - g0[j] - lo[kinv[j]]).max(axis=0)                           # sphere(kp) - G0 - sphere(k), (3,)
        d_lo = (lo - g0[j] - hi[kinv[j]]).min(axis=0)
        need = np.maximum(need, np.maximum(p_hi, d_hi) - np.minimum(p_lo, d_lo) + 1)
    grid = tuple(int(min(n, _smooth(int(x)))) for n, x in zip(ctx.grid, need))
    return grid, tuple(int(x) for x in need)


def q_stars(qs, R):
    """Stars of the q list under the point group, ``q' = q @ R[s]`` mod 1 (fractional reciprocal coordinates).

    Returns ``(representative indices (n_star,), multiplicities (n_star,), star id (nq,))``.
    """
    star = pf.q_star_weights(qs, R)
    reps_arr, sid = np.unique(star, return_inverse=True)
    mult = np.bincount(sid).astype(float)
    return reps_arr.tolist(), mult, sid


# ─────────────────────────────────────────────────────────────────────────────
# the sharded kernel (hoisted w & u_l + mesh all_to_all into by_q sharding)
# ─────────────────────────────────────────────────────────────────────────────
def _kernel(ctx, mesh, grid, nk, nq_pad, n_p, nbt, pb, hoist_w, hoist_ul, dev_cr, dev_cl):
    """Jitted mesh program computing ``c_pad (nq_pad, n_p, nk, nl, nb)`` sharded ``by_q`` via ``all_to_all``."""
    cache = getattr(ctx, "_probe_kernels", None)
    if cache is None:
        cache = {}
        ctx._probe_kernels = cache
    axes = tuple(mesh.axis_names)
    n_dev = int(np.prod([mesh.shape[a] for a in axes]))
    key = (tuple(mesh.devices.flat), axes, tuple(grid), int(nk), int(nq_pad), int(n_p),
           int(nbt), int(pb), bool(hoist_w), bool(hoist_ul), bool(dev_cr), bool(dev_cl))
    if key in cache:
        return cache[key]

    nl, nb, ns = ctx.nl, ctx.nb, ctx.wfn.ns
    ngmax = int(ctx.store.c.shape[-1])
    c_dtype = ctx.store.c.dtype
    n1, n2, n3 = grid
    m_r = n1 * n2 * n3
    need_host_c = (not dev_cr) or (not hoist_ul and not dev_cl)
    if need_host_c:
        if not hasattr(ctx, "_c_host") or getattr(ctx, "_c_host_ref", None) is not ctx.store.c:
            ctx._c_host = np.asarray(ctx.store.c)                   # (nk, nb, ns, ngmax)
            ctx._c_host_ref = ctx.store.c
        c_host = ctx._c_host
        sds_r = jax.ShapeDtypeStruct((nb, ns, ngmax), c_host.dtype)
        sds_l1 = jax.ShapeDtypeStruct((nl, ns, ngmax), c_host.dtype)
        fetch_r = lambda kp: c_host[int(kp)]
        fetch_l1 = lambda k: c_host[int(k), :nl]
    else:
        sds_r = sds_l1 = fetch_r = fetch_l1 = None
    del c_dtype

    def body(kps, kinv, i_r, kq_loc, xi, i_s, i_l, cr_arg, cl_arg):
        # 1. Hoist probe IFFTs w(q, bt, pb, r) ONCE outside one_kp (eliminates nk_loc x redundant IFFTs!)
        if hoist_w:
            def _make_w_q(qa):
                xi_q, is_q = qa

                def _make_w_b(xi_b):
                    wb = jnp.zeros((pb, m_r), xi_b.dtype).at[:, is_q].add(xi_b)
                    return local_ifftn3(wb.reshape(pb, n1, n2, n3))

                return lax.map(_make_w_b, xi_q)

            w_all = lax.map(_make_w_q, (xi, i_s))                   # (nq_pad, nbt, pb, n1, n2, n3)
        else:
            w_all = None

        # 2. Hoist left-window IFFTs u_l(k, r) ONCE across all q (eliminates nq x redundant IFFTs & io_callback!)
        if hoist_ul:
            def _make_ul_k(ka):
                cl_k, il_k = ka
                box = jnp.zeros((nl, ns, m_r), cl_k.dtype).at[:, :, il_k].add(cl_k)
                return local_ifftn3(box.reshape(nl, ns, n1, n2, n3))

            if n_dev > 1:
                # cl_arg is sharded by kp (nk_pad -> nk_loc); IFFT locally and all_gather to all nk!
                ul_loc = lax.map(_make_ul_k, (cl_arg, i_l))
                u_l_all = lax.all_gather(ul_loc, axes, axis=0, tiled=True)[:nk]
            else:
                u_l_all = lax.map(_make_ul_k, (cl_arg[:nk], i_l[:nk]))
        else:
            u_l_all = None

        def one_kp(a):
            if dev_cr:
                kp, ks, ir, cr = a
            else:
                kp, ks, ir = a
                cr = io_callback(fetch_r, sds_r, kp)
            crc = jnp.conj(cr.reshape(nb, ns * ngmax)).T

            def one_q(q_args):
                if hoist_w:
                    k_l, ir_j, w_j = q_args
                else:
                    k_l, ir_j, xi_j, is_j = q_args
                if hoist_ul:
                    u_j = u_l_all[k_l]
                else:
                    cl = cl_arg[k_l] if dev_cl else io_callback(fetch_l1, sds_l1, k_l)
                    box = jnp.zeros((nl, ns, m_r), cl.dtype).at[:, :, i_l[k_l]].add(cl)
                    u_j = local_ifftn3(box.reshape(nl, ns, n1, n2, n3))

                if hoist_w:
                    def one_batch_w(w_b):
                        f = local_fftn3(w_b[:, None, None] * u_j[None]).reshape(pb * nl, ns, m_r)
                        t_g = jnp.take(f, ir_j, axis=-1).reshape(pb * nl, ns * ngmax)
                        return (m_r * (t_g @ crc)).reshape(pb, nl, nb)

                    return lax.map(one_batch_w, w_j)

                def one_batch(xi_jb):
                    wb = jnp.zeros((pb, m_r), u_j.dtype).at[:, is_j].add(xi_jb)
                    w = local_ifftn3(wb.reshape(pb, n1, n2, n3))
                    f = local_fftn3(w[:, None, None] * u_j[None]).reshape(pb * nl, ns, m_r)
                    t_g = jnp.take(f, ir_j, axis=-1).reshape(pb * nl, ns * ngmax)
                    return (m_r * (t_g @ crc)).reshape(pb, nl, nb)

                return lax.map(one_batch, xi_j)

            q_in = (ks, ir, w_all) if hoist_w else (ks, ir, xi, i_s)
            return lax.map(one_q, q_in)

        kp_in = (kps, kinv, i_r, cr_arg) if dev_cr else (kps, kinv, i_r)
        out_loc = lax.map(one_kp, kp_in)                            # (nk_loc, nq_pad, nbt, pb, nl, nb)
        nk_loc = out_loc.shape[0]
        out_loc = out_loc.reshape(nk_loc, nq_pad, nbt * pb, nl, nb)[:, :, :n_p]

        # 3. Mesh all_to_all directly into by_q sharding (zero GPU-0 gather!)
        if n_dev > 1:
            by_q_loc = lax.all_to_all(out_loc, axes, split_axis=1, concat_axis=0, tiled=True)
        else:
            by_q_loc = out_loc
        # by_q_loc: (nk_pad, nq_loc, n_p, nl, nb) -> slice [:nk], transpose to (nq_loc, n_p, nk, nl, nb)
        o = jnp.transpose(by_q_loc[:nk], (1, 2, 0, 3, 4))
        return jnp.take_along_axis(o, kq_loc[:, None, :, None, None], axis=2)

    sh = PS(axes)
    rep = PS()
    il_spec = sh if (hoist_ul and n_dev > 1) else rep
    cr_spec = sh if dev_cr else rep
    cl_spec = sh if (hoist_ul and n_dev > 1) else rep
    in_specs = (sh, sh, sh, sh, rep, rep, il_spec, cr_spec, cl_spec)
    fn = jax.jit(shard_map(body, mesh=mesh, in_specs=in_specs, out_specs=sh, check_vma=False))
    cache[key] = fn
    return fn


@jax.jit
def _assemble(out, kq_sel):
    """out (nk, nq, P, nl, nb) indexed [kp, j, p] -> c (nq, P, nk, nl, nb) indexed [j, p, k] with kp = kq_sel[j, k]."""
    o = jnp.transpose(out, (1, 2, 0, 3, 4))
    return jnp.take_along_axis(o, kq_sel[:, None, :, None, None], axis=2)


def _get_probe_c_dev(ctx, mesh, kps, nk, nk_pad, nl, dev_cr, hoist_ul, dev_cl):
    """Cached device-resident ``(cr_arg, cl_arg)`` for ``project`` without per-call D2H/H2D bounce."""
    c_src = ctx.store.c
    if getattr(ctx, "_probe_c_ref", None) is not c_src:
        ctx._probe_c_cache = {}
        ctx._probe_c_ref = c_src
    cache = ctx._probe_c_cache
    axes = tuple(mesh.axis_names)
    n_dev = int(np.prod([mesh.shape[a] for a in axes]))
    key = (tuple(mesh.devices.flat), axes, int(nk), int(nk_pad), int(nl),
           bool(dev_cr), bool(hoist_ul), bool(dev_cl))
    cached = cache.get(key)
    if cached is not None:
        return cached

    sh = NamedSharding(mesh, PS(axes))
    rep = NamedSharding(mesh, PS())
    c_dtype = c_src.dtype
    is_dev = isinstance(c_src, jax.Array)

    gn_refs = getattr(ctx, "_gn_psi_refs", None)
    gn_cache = getattr(ctx, "_gn_psi_cache", None)
    mesh_key = (tuple(mesh.devices.flat), axes)
    c_rep_cached = (
        gn_cache[mesh_key][0]
        if (gn_refs is not None and gn_refs[0] is c_src and gn_cache is not None and mesh_key in gn_cache)
        else None
    )

    if dev_cr:
        if c_rep_cached is not None and n_dev == 1 and nk_pad == nk:
            cr_arg = pf.device_put_process_local(c_rep_cached, sh)
        elif is_dev:
            c_pad = c_src if nk_pad == nk else c_src[jnp.asarray(kps)]
            cr_arg = pf.device_put_process_local(c_pad, sh)
        else:
            c_np = np.asarray(c_src)
            cr_arg = pf.device_put_process_local(c_np if nk_pad == nk else c_np[kps], sh)
    else:
        cr_arg = pf.device_put_process_local(np.zeros((1,), dtype=c_dtype), rep)

    if hoist_ul and n_dev > 1:
        if dev_cr:
            cl_arg = cr_arg[:, :nl]                                 # pure local slice of sharded cr_arg
        elif is_dev:
            c_l = c_src[:, :nl] if nk_pad == nk else c_src[jnp.asarray(kps), :nl]
            cl_arg = pf.device_put_process_local(c_l, sh)
        else:
            c_np = np.asarray(c_src)
            cl_arg = pf.device_put_process_local(c_np[kps, :nl], sh)
    elif dev_cl:
        if c_rep_cached is not None:
            cl_arg = c_rep_cached[:, :nl]                           # reuse gn_hessian's replicated c_rep
        elif is_dev:
            cl_arg = pf.device_put_process_local(c_src[:, :nl], rep)
        else:
            cl_arg = pf.device_put_process_local(np.asarray(c_src)[:, :nl], rep)
    else:
        cl_arg = pf.device_put_process_local(np.zeros((1,), dtype=c_dtype), rep)

    cache.clear()                                                   # 1-slot cache: release prior mesh immediately
    cache[key] = (cr_arg, cl_arg)
    return cr_arg, cl_arg


def _get_probe_tables_dev(ctx, qs, grid_req, mesh, n_dev, nk, nk_pad, nq, nq_pad, budget):
    """Cached grid, hoisting flags, and device index tables for ``project`` (keyed on ``ctx``)."""
    refs = (ctx.store.g, ctx.sph, ctx.live, ctx.kq)
    prev_refs = getattr(ctx, "_probe_tbl_refs", None)
    if prev_refs is None or any(a is not b for a, b in zip(prev_refs, refs)):
        ctx._probe_grid_cache = {}
        ctx._probe_tbl_cache = {}
        ctx._probe_tbl_refs = refs

    qs_key = tuple(qs)
    grid_key = (qs_key, grid_req)
    grid = ctx._probe_grid_cache.get(grid_key)
    if grid is None:
        if grid_req is None:
            grid = exact_grid(ctx, qs)[0]
        elif isinstance(grid_req, str):
            grid = tuple(ctx.grid)
        else:
            grid = tuple(grid_req)
        if len(ctx._probe_grid_cache) >= 4:
            ctx._probe_grid_cache.pop(next(iter(ctx._probe_grid_cache)))
        ctx._probe_grid_cache[grid_key] = grid

    nl, nb, ns = ctx.nl, ctx.nb, ctx.wfn.ns
    ngmax = int(ctx.store.c.shape[-1])
    m_r = int(np.prod(grid))
    cr_shard_bytes = (nk_pad // n_dev) * nb * ns * ngmax * 16
    dev_cr = cr_shard_bytes <= int(_CR_DEV_HBM_FRACTION * budget)
    cl_bytes = nk * nl * ns * ngmax * 16
    dev_cl = cl_bytes <= int(_CL_DEV_HBM_FRACTION * budget)
    ul_bytes = nk * nl * ns * m_r * 16
    hoist_ul = dev_cl and (ul_bytes <= int(_UL_HOIST_HBM_FRACTION * budget))
    sh_il = bool(hoist_ul and n_dev > 1)

    axes = tuple(mesh.axis_names)
    tbl_key = (qs_key, tuple(grid), tuple(mesh.devices.flat), axes, int(nk_pad), int(nq_pad), sh_il)
    cached = ctx._probe_tbl_cache.get(tbl_key)
    if cached is not None:
        return grid, dev_cr, dev_cl, hoist_ul, cached

    kinv, g0 = _umklapp(ctx, qs)                                    # (nq, nk), (nq, nk, 3)
    g = np.asarray(ctx.store.g, np.int64)                           # (nk, ngmax, 3)
    i_s = _flat(_signed(np.asarray(ctx.sph)[qs], ctx.grid), grid)   # (nq, ng)
    a_l = _flat(g, grid)                                            # (nk, ngmax)
    a_r = np.transpose(_flat(g[None, :, :, :] - g0[:, :, None, :], grid), (1, 0, 2))   # (nk, nq, ngmax)

    kps = np.arange(nk_pad, dtype=np.int32) % nk
    q_idx_pad = np.concatenate([np.arange(nq, dtype=np.int32), np.zeros(nq_pad - nq, dtype=np.int32)])
    i_s_pad = i_s[q_idx_pad]
    kinv_pad = kinv[q_idx_pad]                                      # (nq_pad, nk)
    a_r_pad = a_r[:, q_idx_pad, :]                                  # (nk, nq_pad, ngmax)
    kq_pad = np.asarray(ctx.kq, np.int32)[np.asarray(qs)[q_idx_pad]]   # (nq_pad, nk)

    sh = NamedSharding(mesh, PS(axes))
    rep = NamedSharding(mesh, PS())
    put_sh = lambda a: pf.device_put_process_local(np.asarray(a), sh)
    put_rep = lambda a: pf.device_put_process_local(np.asarray(a), rep)

    entry = (
        kps,
        put_sh(kps),
        put_sh(kinv_pad.T[kps]),
        put_sh(a_r_pad[kps]),
        put_sh(kq_pad),
        put_rep(i_s_pad),
        put_sh(a_l[kps]) if sh_il else put_rep(a_l),
    )
    ctx._probe_tbl_cache.clear()                                    # 1-slot cache: bound HBM
    ctx._probe_tbl_cache[tbl_key] = entry
    return grid, dev_cr, dev_cl, hoist_ul, entry


def project(ctx, xi, qs, grid=None, batch=None, mesh=None, stats=None):
    """c[j, p, k, m, n] of ``place_lib`` for probe amplitudes ``xi (nq, P, ng)`` on the q indices ``qs``.

    grid   None: ``exact_grid(ctx, qs)``;  "full": the FFT grid of the file;  or a 3-tuple
    batch  probes per batch (None: byte-bounded products per device)
    mesh   ``jax.sharding.Mesh`` (None: all devices)
    stats  optional dict, filled with ``grid``, ``batch``, ``n_dev``, ``t_tables``, ``t_kernel`` (seconds)
    Returns c (nq, P, nk, nl, nb) complex128 (sharded ``by_q`` when ``nq % n_dev == 0``).
    """
    t0 = time.time()
    qs = [int(q) for q in qs]
    grid_req = None if grid is None else ("full" if isinstance(grid, str) else tuple(grid))
    mesh = default_mesh() if mesh is None else mesh
    axes = tuple(mesh.axis_names)
    n_dev = int(np.prod([mesh.shape[a] for a in axes]))
    budget = pf._rank_hbm_budget_bytes(mesh)
    nq, n_p, ng = xi.shape
    nk, nl, ns = ctx.wfn.nk, ctx.nl, ctx.wfn.ns
    nk_pad = -(-nk // n_dev) * n_dev
    nq_pad = -(-nq // n_dev) * n_dev

    grid, dev_cr, dev_cl, hoist_ul, tbl = _get_probe_tables_dev(
        ctx, qs, grid_req, mesh, n_dev, nk, nk_pad, nq, nq_pad, budget)
    kps, kps_d, kinv_d, ar_d, kq_d, is_d, il_arg = tbl

    m_r = int(np.prod(grid))
    if batch is None:
        prod_budget = min(5_000_000_000, max(64 << 20, budget // 4))
        batch = max(1, int(prod_budget // max(1, nl * ns * m_r * 16)))
    nbt = -(-n_p // min(batch, n_p))
    pb = -(-n_p // nbt)

    xi_b = np.zeros((nq_pad, nbt * pb, ng), np.complex128)
    xi_b[:nq, :n_p] = xi
    if nq_pad > nq:
        xi_b[nq:] = xi_b[0:1]

    w_bytes = nq_pad * nbt * pb * m_r * 16
    hoist_w = w_bytes <= int(_W_HOIST_HBM_FRACTION * budget)

    rep = NamedSharding(mesh, PS())
    xi_d = pf.device_put_process_local(xi_b.reshape(nq_pad, nbt, pb, ng), rep)
    cr_arg, cl_arg = _get_probe_c_dev(ctx, mesh, kps, nk, nk_pad, nl, dev_cr, hoist_ul, dev_cl)

    fn = _kernel(ctx, mesh, grid, nk, nq_pad, n_p, nbt, pb, hoist_w, hoist_ul, dev_cr, dev_cl)
    t1 = time.time()
    c_pad = fn(kps_d, kinv_d, ar_d, kq_d, xi_d, is_d, il_arg, cr_arg, cl_arg)
    c = c_pad if nq_pad == nq else c_pad[:nq]
    c.block_until_ready()
    if stats is not None:
        stats.update(
            grid=list(grid), batch=int(pb), n_batch=int(nbt), n_dev=int(n_dev),
            hoist_w=bool(hoist_w), hoist_ul=bool(hoist_ul),
            t_tables=t1 - t0, t_kernel=time.time() - t1,
        )
    return c


def fast_probes(ctx, n_rand=32, seed=0, weight="coulomb", n_det=1, q_subset=None, grid=None, batch=None, mesh=None,
                star_mult=None):
    """Drop-in for ``place_lib.Probes(ctx, n_rand, seed, weight, n_det, q_subset)`` / ``place_nio.make_probes``."""
    p = pl.Probes.__new__(pl.Probes)
    p.ctx, p.n_rand, p.n_det, p.weight, p.batch = ctx, int(n_rand), int(n_det), weight, batch
    p.qs = list(range(len(ctx.qs))) if q_subset is None else [int(q) for q in q_subset]
    p.n_probe = p.n_rand + p.n_det
    p.stats = {}
    mult = None if star_mult is None else np.asarray(star_mult, float)

    def draw(seed):
        t0 = time.time()
        p.xi, p._v, p._live, p._top = draw_xi(ctx, p.qs, p.n_rand, p.n_det, seed, weight)
        p.t_draw = time.time() - t0
        t0 = time.time()
        c = project(ctx, p.xi, p.qs, grid=grid, batch=batch, mesh=mesh, stats=p.stats)
        if mult is not None:
            c = c * jnp.asarray(np.sqrt(mult))[:, None, None, None, None]
        p.c = c
        a2 = jnp.abs(c) ** 2
        p.norm = np.asarray(jnp.sum(a2, axis=(1, 2, 3, 4)))
        p.norm_occ = np.asarray(jnp.sum(a2[..., :ctx.nocc], axis=(1, 2, 3, 4)))
        p.t_project = time.time() - t0
        return p

    p.draw = draw
    return draw(seed)


def rank_profile(c, rel=(1e-2, 1e-3, 1e-4, 1e-6)):
    """Singular values of c[j, :, k] as a (P nl) x nb matrix, per (q, k)."""
    c = np.asarray(c)
    nq, n_p, nk, nl, nb = c.shape
    sv = np.zeros((nq, nk, min(n_p * nl, nb)))
    for j in range(nq):
        for k in range(nk):
            sv[j, k] = np.linalg.svd(c[j, :, k].reshape(n_p * nl, nb), compute_uv=False)
    cum = np.cumsum(sv ** 2, axis=-1) / np.sum(sv ** 2, axis=-1, keepdims=True)
    return dict(sv=sv / sv[..., :1], rank=np.array([(sv > r * sv[..., :1]).sum(axis=-1) for r in rel]),
                energy_rank=np.array([(cum < 1.0 - r ** 2).sum(axis=-1) + 1 for r in rel]), rel=list(rel))
