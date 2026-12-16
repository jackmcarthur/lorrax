"""General band-parallel FACE probe projection for arbitrary ``(nk, nq, ns, nb, P)``.

Distributes left bands across all ``P >= 2`` devices instead of padding ``k`` to a
multiple of ``P``, while keeping the canonical alias-free FFT box, all ``k/q`` pairs,
scalar (``ns=1``), spinor (``ns=2``), and bispinor (``ns=4``, Lorentz vertices,
exact Kramers TRS) wavefunctions, and
general output shardings across arbitrary ``P`` (including when ``n_probes % P != 0``).
"""
from __future__ import annotations

import hashlib
import math

import jax
from jax import lax, shard_map
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
import numpy as np

from common.collectives import (
    agree_io_error,
    all_gather_processes,
    device_put_process_local,
    device_put_process_tiles,
)
from common.sphere_fft import SphereBoxPlan

from .face_grid import (
    _PROGRAMS,
    _allocator_room,
    _apply_vertex_right,
    _extract_trs_k_meta,
    _face_room_bytes,
    _safe_delete_arr,
)

_SHARDED_STAGE_BYTES = 256 << 20
_G_PACK_OFF = np.int64(1 << 20)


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


def _pack_g_int64(g_arr: np.ndarray) -> np.ndarray:
    """Pack integer 3D G-vectors ``(ng, 3)`` into signed int64 keys (valid for ``|g_a| < 2^20``)."""
    g = np.asarray(g_arr, dtype=np.int64)
    return (
        ((g[:, 0] + _G_PACK_OFF) << np.int64(42))
        | ((g[:, 1] + _G_PACK_OFF) << np.int64(21))
        | (g[:, 2] + _G_PACK_OFF)
    )


def _k_minus_q(kq) -> np.ndarray:
    """``kinv (n_q, n_k) int32`` with ``kq[q, kinv[q, k]] == k``."""
    kq_a = np.asarray(kq, dtype=np.int64)
    kinv = np.argsort(kq_a, axis=1)
    if not np.array_equal(
        np.take_along_axis(kq_a, kinv, axis=1),
        np.broadcast_to(np.arange(kq_a.shape[1]), kq_a.shape),
    ):
        raise ValueError("GATE refine_kq_table: kq rows must be permutations of k indices")
    return kinv.astype(np.int32)


def _umklapp(kpts, qpts, kq) -> tuple[np.ndarray, np.ndarray]:
    """``kinv[j, kp]`` and integer umklapp ``g0[j, kp] = k + q_j - k_kp``."""
    kinv = _k_minus_q(kq)
    kp = np.asarray(kpts, dtype=np.float64)
    d = kp[kinv] + np.asarray(qpts, dtype=np.float64)[:, None, :] - kp[None, :, :]
    g0 = np.rint(d)
    if np.abs(d - g0).max() > 1e-9:
        raise ValueError(
            f"GATE refine_kq_table: got k + q - k[kq] off integers by {np.abs(d - g0).max():.1e}"
        )
    return kinv.astype(np.int32), g0.astype(np.int64)


def _alias_free_box(miller, live, probe_miller, kinv, g0, fft_grid) -> tuple[int, int, int]:
    """Smallest FFT-friendly box on which ``F[w_p * u_l](G_r - g0)`` is algebraically alias-free."""
    m = np.asarray(miller, dtype=np.int64)
    big = np.iinfo(np.int64).max
    lo = np.where(live[..., None], m, big).min(axis=1)
    hi = np.where(live[..., None], m, -big).max(axis=1)
    p_lo, p_hi = np.min(probe_miller, axis=0), np.max(probe_miller, axis=0)
    need = np.maximum(p_hi - p_lo + 1, (hi - lo + 1).max(axis=0))
    for j in range(len(kinv)):
        lo_l, hi_l = lo[kinv[j]], hi[kinv[j]]
        pos_max = (p_hi[None, :] + hi_l - lo + g0[j]).max(axis=0)
        neg_max = (hi - g0[j] - lo_l - p_lo[None, :]).max(axis=0)
        need = np.maximum(need, np.maximum(pos_max, neg_max) + 1)
    return tuple(int(min(int(n), _smooth_box(int(x)))) for n, x in zip(fft_grid, need))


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


def _metadata(problem, nk: int):
    """Extract validated ``(parents, pos, flip, ns)`` for arbitrary ``nk`` and ``ns in (1, 2, 4)``."""
    reader = problem.read_psi_G
    shape = getattr(reader, "psi_shape", None)
    if (getattr(reader, "sharded_carrier", None) is not None
            or getattr(problem, "ibz_table", None) is not None
            or shape is None or len(shape) != 3
            or int(shape[1]) not in (1, 2, 4)
            or int(shape[2]) != int(problem.live.shape[1])
            or any(not 0 <= int(start) < int(end) <= int(shape[0])
                   for start, end in (problem.left, problem.right))):
        return None
    ns = int(shape[1])
    parents, pos, flip = _extract_trs_k_meta(reader, nk)
    if pos is None or flip is None:
        return list(range(nk)), np.arange(nk, dtype=np.int32), np.zeros(nk, dtype=bool), ns
    if (len(parents) < 1 or pos.shape != (nk,) or flip.shape != (nk,)
            or np.any(pos < 0) or np.any(pos >= len(parents))
            or not np.array_equal(np.asarray(parents)[pos[~flip]], np.flatnonzero(~flip))
            or not np.array_equal(np.sort(parents), np.flatnonzero(~flip))):
        return None
    return list(parents), np.asarray(pos, dtype=np.int32), np.asarray(flip, dtype=bool), ns


def _trs_maps(miller: np.ndarray, live: np.ndarray, kpts: np.ndarray,
              parents: list[int], pos: np.ndarray, flip: np.ndarray):
    """Build per-k G-gather ``(idx, valid)`` verifying every ``-k`` partner is an exact bijection."""
    nk, ng = live.shape
    idx = np.tile(np.arange(ng, dtype=np.int32), (nk, 1))
    valid = live.copy()
    for i in np.flatnonzero(flip):
        p = int(parents[int(pos[i])])
        shift = kpts[p] + kpts[i]
        if not np.all(np.abs(shift - np.rint(shift)) < 1e-9):
            return None
        idx[i], valid[i], ok = _trs_g_gather_map(miller[p], live[p], kpts[p], miller[i], live[i], kpts[i])
        if not ok:
            return None
    return idx, valid


def _geometry(problem, qpts, pm, fft_grid, parents, pos, flip):
    """Shared compact FFT indices in left-k order plus validated TRS gather tables."""
    pm_a = np.asarray(pm, dtype=np.int64)
    miller = np.asarray(problem.miller)
    live = np.asarray(problem.live, dtype=bool)
    kq = np.asarray(problem.kq, dtype=np.int32)
    kpts = np.asarray(problem.kpts, dtype=np.float64)
    kinv, g0 = _umklapp(kpts, qpts, kq)
    grid = _alias_free_box(miller, live, pm_a, kinv, g0, fft_grid)
    ir = miller[None] - g0[:, :, None, :]
    mask = np.broadcast_to(live[None], ir.shape[:-1])
    ws = _axis_supports(pm_a, None, grid)
    ls = _axis_supports(miller, live, grid)
    rs = _axis_supports(ir, mask, grid)
    iw = _flat_compact(pm_a, grid, ws)
    il = _flat_compact(miller, grid, ls, mask=live, dead_value=int(np.prod(list(map(len, ls)))))
    ir = _flat_compact(ir, grid, rs, mask=mask)
    ir = ir[np.arange(len(kq))[:, None], kq].transpose(1, 0, 2)
    trs_m = _trs_maps(miller, live, kpts, parents, pos, flip)
    if trs_m is None:
        return None
    idx, valid = trs_m
    return grid, (ws, ls, rs), (iw, il, ir, kq.T, idx, valid, pos, flip)


def _output_spec(nq: int, npb: int, nk: int, nl: int, nr: int, nd: int, axes: tuple[str, ...], *, keep_padded: bool):
    """Output PartitionSpec and q-extent matching ``project_probes`` & ``split_probe_couplings`` for any ``P``."""
    if keep_padded:
        nq_pad = -(-int(nq) // int(nd)) * int(nd)
        return P(axes), nq_pad, True
    if npb % nd == 0:
        return P(None, axes), int(nq), True
    if nq % nd == 0:
        return P(axes), int(nq), True
    if nk % nd == 0:
        return P(None, None, axes), int(nq), True
    if nl % nd == 0:
        return P(None, None, None, axes), int(nq), True
    if nr % nd == 0:
        return P(None, None, None, None, axes), int(nq), True
    return P(), int(nq), False


def _program(mesh, grid, supports, plan, out_spec, *, cache: dict, vertices: tuple[int, ...] = (0,)):
    """Compile Eq. 6 per FFT support and band/probe blocking for ``ns in (1, 2, 4)`` and ``vertices``."""
    nq_in, nq_out, nl_out, nr_out, _, _, ns, n_parents, pb = plan
    verts = tuple(int(v) for v in vertices)
    if not verts or any(v < 0 or v > 3 for v in verts):
        raise ValueError(f"face_projection._program: vertices must be nonempty with entries in 0..3; got {verts}")
    n_v = len(verts)
    multi_v = (verts != (0,))
    if multi_v and int(ns) != 4:
        raise ValueError(
            f"face_projection._program: non-scalar vertices {verts} require 4-spinor wavefunctions (ns=4); got ns={ns}"
        )
    sup_key = tuple(tuple(a.tobytes() for a in group) for group in supports)
    key = ("face_band_projection", mesh, grid, sup_key, plan, out_spec, verts)
    if key in cache:
        return cache[key]
    axes = tuple(mesh.axis_names)
    mr = int(np.prod(grid))
    sw, sl, pw, pl, pr = _probe_sphere_plans(grid, *supports, mesh)

    def local(left, right, xi, iw, il, ir, kp, idx, valid, pos, flip):
        # Both windows arrive band-sharded across P, one array per parent k.
        # Only the right window is all-gathered along the leading axis (axis=0).
        lc = jnp.stack(left)                                                 # (n_parents, ll, ns, ng)
        rc_raw = lax.all_gather(jnp.stack(right, axis=1), axes, axis=0, tiled=True)
        rc = rc_raw.swapaxes(0, 1)                                           # (n_parents, pad_r, ns, ng)
        nq, npb, ngp = xi.shape
        nl, nr, ng = lc.shape[1], rc.shape[1], lc.shape[3]

        def unfold(parent, t):
            p, conj, j, mask = t
            source = parent[p]                                               # (nb_loc, ns, ng)

            def do_trs(a):
                g = jnp.take(a, j, axis=2, mode="clip")
                c = jnp.conj(g)
                if ns == 2:
                    # Exact Kramers T: (T psi)_0 = +conj(psi_1), (T psi)_1 = -conj(psi_0).
                    return jnp.stack((c[:, 1, :], -c[:, 0, :]), axis=1)
                if ns == 4:
                    return jnp.stack((c[:, 1, :], -c[:, 0, :], c[:, 3, :], -c[:, 2, :]), axis=1)
                return c

            block = lax.cond(conj, do_trs, lambda a: a, source)
            return jnp.where(mask[None, None, :], block, 0.0)

        crc = lax.map(lambda t: jnp.conj(unfold(rc, t)), (pos, flip, idx, valid))  # (nk, pad_r, ns, ng)
        batched = xi.reshape(nq * (npb // pb), pb, ngp)
        w_all = lax.map(lambda z: pw(sw.scatter_to_compact(z, iw, compact_index=True)), batched)
        w_all = w_all.reshape(nq, npb // pb, pb, *grid)

        def one_k(args):
            trans, map_l, map_r, pairs = args
            u = pl(sl.scatter_to_compact(unfold(lc, trans), map_l, compact_index=True))  # (ll, ns, *grid)

            def one_q(data):
                w, gr, partner = data
                if not multi_v:
                    right_k = crc[partner].reshape(nr, ns * ng)

                    def one_batch(wb):
                        f = pr(wb[:, None, None] * u[None]).reshape(pb * nl, ns, -1)
                        tg = jnp.take(f, gr, axis=2, mode="clip").reshape(pb * nl, ns * ng)
                        return (mr * (tg @ right_k.T)).reshape(pb, nl, nr)

                    return lax.map(one_batch, w).reshape(npb, nl, nr)

                # Share ONE 3D FFT pass across all Lorentz vertices via batched GEMM on crc[partner]!
                right_k = jnp.concatenate(
                    [_apply_vertex_right(crc[partner], v, axis=1, conjugate=True).reshape(nr, ns * ng)
                     for v in verts],
                    axis=0,
                )                                                            # (n_v * nr, ns * ng)

                def one_batch_v(wb):
                    f = pr(wb[:, None, None] * u[None]).reshape(pb * nl, ns, -1)
                    tg = jnp.take(f, gr, axis=2, mode="clip").reshape(pb * nl, ns * ng)
                    return (mr * (tg @ right_k.T)).reshape(pb, nl, n_v, nr)

                return lax.map(one_batch_v, w).reshape(npb, nl, n_v, nr)

            return lax.map(one_q, (w_all, map_r, pairs))

        c = lax.map(one_k, ((pos, flip, idx, valid), il, ir, kp))
        if not multi_v:
            return c.transpose(1, 2, 0, 3, 4)
        # c: (nk, nq, npb, nl, n_v, nr) -> (n_v * nq, npb, nk, nl, nr) [vertex-major]
        return c.transpose(4, 1, 2, 0, 3, 5).reshape(n_v * nq, npb, c.shape[0], nl, nr)

    kernel = jax.jit(shard_map(
        local, mesh=mesh, in_specs=(P(axes), P(axes)) + (P(),) * 9,
        out_specs=P(None, None, None, axes), check_vma=False))

    def _trim(c):
        out = c[..., :nl_out, :nr_out]
        if nq_out > nq_in:
            out = jnp.pad(out, ((0, nq_out - nq_in), (0, 0), (0, 0), (0, 0), (0, 0)))
        return out

    trim = jax.jit(_trim, out_shardings=NamedSharding(mesh, out_spec))
    if len(cache) >= 64:
        cache.clear()
    cache[key] = (kernel, trim)
    return cache[key]


def _plan(problem, xi, nd: int, ns: int, n_parents: int, grid, axes: tuple[str, ...],
          budget: float, table_bytes: int, resident: int, *, keep_padded: bool, n_vertices: int = 1):
    """Choose probe batch ``pb`` and output sharding with bounded staging and FFT workspace."""
    if not (math.isfinite(budget) and budget > 0.0):
        return None
    (l0, l1), (r0, r1) = problem.left, problem.right
    nl, nr = int(l1) - int(l0), int(r1) - int(r0)
    ll, rr = -(-nl // nd), -(-nr // nd)
    nk, ng = map(int, problem.live.shape)
    nq_base, npb, _ = map(int, xi.shape)
    nq = int(n_vertices) * nq_base
    mr = int(np.prod(grid))
    if min(ll, rr) < 1 or max(ll, rr) * ns * ng * 16 > _SHARDED_STAGE_BYTES:
        return None
    out_spec, nq_out, sharded_out = _output_spec(nq, npb, nk, nl, nr, nd, axes, keep_padded=keep_padded)
    base = (2 * n_parents * (ll + rr) + (nk + n_parents) * rr * nd) * ns * ng
    out_pad_dev = 16 * nq * npb * nk * ll * rr * nd
    out_tot = 16 * nq_out * npb * nk * nl * nr
    out_dev = (out_tot // nd) if sharded_out else out_tot
    fixed = 16 * (base + nq_base * npb * mr) + 2 * out_pad_dev + out_dev + int(xi.nbytes) + int(table_bytes) + int(resident)
    fft = 16 * ll * ns * mr
    for pb in range(min(4, npb), 0, -1):
        if npb % pb == 0 and pb * fft <= 0.08 * budget and fixed + (2 + 5 * pb) * fft <= 0.70 * budget:
            plan = (nq, nq_out, nl, nr, ll * nd, rr * nd, ns, n_parents, pb)
            return plan, out_spec, out_dev
    return None


def _project(problem, xi, parents, mesh, grid, supports, tables, plan, out_spec, *, cache: dict,
             vertices: tuple[int, ...] = (0,)):
    _, _, _, _, pad_l, pad_r, _, _, _ = plan
    axes = tuple(mesh.axis_names)
    by_band = NamedSharding(mesh, P(axes))
    kernel, trim = _program(mesh, grid, supports, plan, out_spec, cache=cache, vertices=vertices)

    def stage(a, rows):
        def tile(index):
            start, stop, _ = index[0].indices(rows)
            block = np.asarray(a[index], dtype=np.complex128)
            tail = stop - start - len(block)
            return np.pad(block, ((0, tail), (0, 0), (0, 0))) if tail else block

        return device_put_process_tiles((rows, a.shape[1], a.shape[2]), by_band, tile)

    left, right = [], []
    xi_d = padded = result = None
    try:
        error = None
        try:
            for k in parents:
                psi = np.asarray(problem.read_psi_G(int(k)))
                if psi.shape != tuple(problem.read_psi_G.psi_shape):
                    raise ValueError(f"inconsistent FACE parent k={k} shape {psi.shape}")
                left.append(stage(psi[slice(*problem.left)], pad_l))
                right.append(stage(psi[slice(*problem.right)], pad_r))
            xi_d = device_put_process_local(np.ascontiguousarray(xi), NamedSharding(mesh, P()))
        except Exception as exc:
            error = exc
        agree_io_error(error, path="FACE", stage="stage probe bands")
        padded = kernel(tuple(left), tuple(right), xi_d, *tables)
        result = trim(padded)
        return result
    finally:
        for a in (*left, *right, xi_d, padded):
            if a is not result:
                _safe_delete_arr(a)


def _prepare(problem, exact, qpts, probe_miller, xi_both, xi_val, fft_grid, nd: int,
             axes: tuple[str, ...], budget: float, *, keep_padded: bool, vertices: tuple[int, ...] = (0,)):
    """Admit projection(s) before staging anything."""
    nk, ng = map(int, problem.live.shape)
    nq = int(len(qpts))
    n_v = len(vertices)
    if nq < 1 or nk < 1 or n_v < 1 or nq * nk * ng * 3 * 8 > _SHARDED_STAGE_BYTES:
        return None
    xis = (xi_both,) if exact is None else (xi_both, xi_val)
    if any(x is None or x.ndim != 3 or x.shape[0] != nq or x.shape[2] != len(probe_miller)
           or x.shape[1] < 1 or x.nbytes > _SHARDED_STAGE_BYTES for x in xis):
        return None
    if exact is not None and any(
        getattr(problem, key) is not getattr(exact, key) for key in ("miller", "live", "kpts", "kq")
    ):
        return None
    sk = _metadata(problem, nk)
    if sk is None:
        return None
    parents_sk, pos_sk, flip_sk, ns = sk
    if vertices != (0,) and ns != 4:
        return None
    # Smart activation: trigger whenever band-sharding eliminates k-padding waste or saves TRS parent FFTs.
    if (nk % nd == 0) and (len(parents_sk) >= nk):
        return None

    ex = None
    if exact is not None:
        ex = _metadata(exact, nk)
        if ex is None or ex[3] != ns:
            return None

    geometry = _geometry(problem, qpts, probe_miller, fft_grid, parents_sk, pos_sk, flip_sk)
    if geometry is None:
        return None
    grid, supports, maps_sk = geometry
    table_bytes = sum(a.nbytes for a in maps_sk)
    if table_bytes > _SHARDED_STAGE_BYTES:
        return None

    first = _plan(problem, xi_both, nd, ns, len(parents_sk), grid, axes, budget, table_bytes, 0,
                  keep_padded=keep_padded, n_vertices=n_v)
    if first is None:
        return None

    if exact is None:
        return parents_sk, None, grid, supports, maps_sk, None, first[:2], None

    parents_ex, pos_ex, flip_ex, _ = ex
    same_trs = (
        parents_ex == parents_sk
        and np.array_equal(pos_ex, pos_sk)
        and np.array_equal(flip_ex, flip_sk)
    )
    if same_trs:
        maps_ex = None
    else:
        trs_ex = _trs_maps(
            np.asarray(problem.miller), np.asarray(problem.live, dtype=bool),
            np.asarray(problem.kpts, dtype=np.float64), parents_ex, pos_ex, flip_ex,
        )
        if trs_ex is None:
            return None
        idx_ex, valid_ex = trs_ex
        maps_ex = (idx_ex, valid_ex, pos_ex, flip_ex)
        if table_bytes + sum(a.nbytes for a in maps_ex) > _SHARDED_STAGE_BYTES:
            return None

    second = _plan(exact, xi_val, nd, ns, len(parents_ex), grid, axes, budget, table_bytes, first[2],
                   keep_padded=keep_padded, n_vertices=n_v)
    if second is None:
        return None
    return parents_sk, parents_ex, grid, supports, maps_sk, maps_ex, first[:2], second[:2]


def project_pair(problem, exact, qpts, probe_miller, xi_both, xi_val, *,
                 fft_grid, mesh, card_bytes: float | None = None,
                 keep_padded: bool = False, cache: dict | None = None,
                 vertices: tuple[int, ...] = (0,)):
    """Band-parallel Eq. 6 couplings ``(both, validation)`` for arbitrary ``(nk, nq, ns, P >= 2)``, or ``None``.

    Activates whenever ``P >= 2`` and ``(nk % P != 0 or n_trs_parents < nk)`` and memory fits
    within agreed live room :func:`_face_room_bytes`. Compiled programs are stored in ``cache``
    (``refine_probes._SHARDED_PROBE_CACHE`` when passed by ``refine_stage``, else ``_PROGRAMS``).
    """
    nd = int(mesh.devices.size)
    if nd < 2:
        return None
    verts = tuple(int(v) for v in vertices)
    if not verts or any(v < 0 or v > 3 for v in verts):
        raise ValueError(f"face_projection.project_pair: vertices must be nonempty with entries in 0..3; got {verts}")
    axes = tuple(mesh.axis_names)
    if card_bytes is not None:
        budget = _face_room_bytes(mesh, float(card_bytes))
    else:
        alloc = _allocator_room()
        budget = float(alloc) if alloc is not None else float(1 << 34)
    prog_cache = _PROGRAMS if cache is None else cache

    prepared = error = None
    try:
        prepared = _prepare(problem, exact, qpts, probe_miller, xi_both, xi_val, fft_grid,
                            nd, axes, budget, keep_padded=bool(keep_padded), vertices=verts)
    except Exception as exc:
        error = exc
    agree_io_error(error, path="FACE", stage="plan probe bands")

    digest = np.zeros(32, np.uint8)
    if prepared is not None:
        parents_sk, parents_ex, grid, supports, maps_sk, maps_ex, first, second = prepared
        sig_payload = (
            tuple(parents_sk),
            None if parents_ex is None else tuple(parents_ex),
            grid, first, second, verts,
            xi_both.shape,
            None if xi_val is None else xi_val.shape,
            tuple(a.shape for a in maps_sk),
            None if maps_ex is None else tuple(a.shape for a in maps_ex),
        )
        signature = hashlib.sha256(repr(sig_payload).encode())
        for group in supports:
            for axis in group:
                signature.update(len(axis).to_bytes(8, "little"))
                signature.update(axis.tobytes())
        digest = np.frombuffer(signature.digest(), dtype=np.uint8)
    every = all_gather_processes(digest)
    if np.any(~np.any(every, axis=1)):
        return None
    if np.any(every != every[0]):
        raise ValueError(
            "GATE refine_projection: got inconsistent band or FFT layouts across ranks, "
            "want identical inputs before probe collectives. Check the WFN and probe settings."
        )

    rep = NamedSharding(mesh, P())
    tables_sk: list = []
    tables_ex_extra: list = []
    both = validation = None
    try:
        try:
            for a in maps_sk:
                tables_sk.append(device_put_process_local(np.ascontiguousarray(a), rep))
            if maps_ex is not None:
                for a in maps_ex:
                    tables_ex_extra.append(device_put_process_local(np.ascontiguousarray(a), rep))
        except Exception as exc:
            error = exc
        agree_io_error(error, path="FACE", stage="stage projection indices")
        both = _project(problem, xi_both, parents_sk, mesh, grid, supports, tables_sk,
                        first[0], first[1], cache=prog_cache, vertices=verts)
        if exact is None:
            return both, None
        tables_ex = tables_sk if maps_ex is None else (tables_sk[:4] + tables_ex_extra)
        validation = _project(exact, xi_val, parents_ex, mesh, grid, supports, tables_ex,
                              second[0], second[1], cache=prog_cache, vertices=verts)
        return both, validation
    finally:
        for a in (*tables_sk, *tables_ex_extra):
            _safe_delete_arr(a)
        if exact is not None and validation is None:
            _safe_delete_arr(both)
