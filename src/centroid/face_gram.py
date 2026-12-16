"""General tiled TRS + Hermitian k+q Gram contraction for the FACE owners route.

Supports scalar (``ns=1``), spinor (``ns=2``, Kramers TRS), and bispinor (``ns=4``,
Lorentz vertices) systems, arbitrary ``(nk, nq, nb, P)`` with zero hardcoded benchmark specializations:
  - Small-``nq`` regime (``nq <= 8`` and ``nk * nq <= 128``): unrolls ``q`` with
    ``lax.optimization_barrier`` per ``q`` output (prevents multi-q register spill
    for all ``nb``).
  - Large-``nq`` regime (``nq > 8`` or ``nk * nq > 128``): uses ``lax.scan`` over
    ``q`` indexing TRS-expanded projectors dynamically (zero XLA unroll blowup).
  - Topology-aware Hermitian mirroring: uses intra-node NVLink ``to_transpose_partner``
    to halve GEMM FLOPs on single-node square meshes (``px == py <= 2``), and
    builds upper tiles locally with zero cross-node ``ppermute`` inside ``lax.scan``
    on multi-node meshes (``px >= 3``, i.e. ``P = 9, 16, 25, 36, ...``).
  - Tile extents are bucketed to coarse power-of-2 / 64-multiples so compiled
    programs in ``_PROGRAMS`` never thrash on live allocator room fluctuations.
"""
from __future__ import annotations

import math

import jax
from jax import lax, shard_map
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
import numpy as np

from common.collectives import device_put_process_local_cached, to_transpose_partner
from .face_grid import (
    _PROGRAMS,
    _TRS_ST_PERM_4,
    _TRS_ST_SIGN_4,
    _apply_vertex_pair_flat,
)

_MAX_TILE_BYTES = 512 << 20


class _BoundScalarJit:
    """Thin callable binding default trailing replicated scalar(s) onto a cached JIT executable.

    ZERO extra JIT compilation: calling or lowering invokes the exact same cached executable in
    ``_PROGRAMS`` (accessible via ``._jit``) with trailing ``jnp.float64`` / ``jnp.bool_`` operand(s).
    """

    def __init__(self, fn, mesh, defaults: tuple[tuple[object, object], ...], *, n_base_args: int):
        self._jit = fn
        self._mesh = mesh
        self._defaults = defaults
        self._n_base = int(n_base_args)

    def _extra_vals(self, n_given: int):
        rep = NamedSharding(self._mesh, P())
        missing = self._defaults[max(0, int(n_given) - self._n_base):]
        return tuple(
            device_put_process_local_cached(np.asarray(val, dtype=dt), rep)
            for dt, val in missing
        )

    def _extra_avals(self, n_given: int):
        rep = NamedSharding(self._mesh, P())
        missing = self._defaults[max(0, int(n_given) - self._n_base):]
        return tuple(
            jax.ShapeDtypeStruct((), jnp.dtype(dt), sharding=rep)
            for dt, _ in missing
        )

    def __call__(self, *args):
        return self._jit(*args, *self._extra_vals(len(args)))

    def lower(self, *args, **kwargs):
        return self._jit.lower(*args, *self._extra_avals(len(args)), **kwargs)

    def _cache_size(self) -> int:
        return self._jit._cache_size()


def _trace_g(x, kq, left, right, q_vertex=None):
    """``Re tr G_q (n_q,)`` from replicated ``X (nk, nb, ns, N)`` (supports vertex-tagged ``ns=4``)."""
    (l0, l1), (r0, r1) = left, right
    dl = jnp.einsum("kmsu,kmtu->kstu", jnp.conj(x[:, l0:l1]), x[:, l0:l1])
    dr = jnp.einsum("knsu,kntu->kstu", jnp.conj(x[:, r0:r1]), x[:, r0:r1])
    dr_c = jnp.conj(dr)
    if q_vertex is None or int(x.shape[2]) != 4:
        return jnp.real(jnp.einsum("kstu,qkstu->q", dl, dr_c[kq]))
    nk, _, _, n_pts = dl.shape
    dl16 = dl.reshape(nk, 16, n_pts)
    dr16 = dr_c.reshape(nk, 16, n_pts)
    return lax.map(
        lambda a: jnp.real(jnp.einsum("kau,kau->", dl16, _apply_vertex_pair_flat(dr16[a[0]], a[1], axis=1))),
        (kq, q_vertex),
    )


def _trs_gram_schedule(nk: int, k_indices: list[int], trs_parent_h, trs_is_conj_h):
    """Build exact ``(k_indices, trs_parent, trs_is_conj, k_fwd, k_bwd, has_bwd)`` for TRS single-pass Gram."""
    if trs_parent_h is not None and trs_is_conj_h is not None and len(k_indices) < int(nk):
        nk_trs = len(k_indices)
        tp = np.asarray(trs_parent_h, dtype=np.int32)
        tc = np.asarray(trs_is_conj_h, dtype=bool)
        k_fwd = np.full(nk_trs, -1, dtype=np.int32)
        k_bwd = np.full(nk_trs, -1, dtype=np.int32)
        has_bwd = np.zeros(nk_trs, dtype=bool)
        ok = True
        for k in range(int(nk)):
            p = int(tp[k])
            if p < 0 or p >= nk_trs:
                ok = False
                break
            if not tc[k]:
                if k_fwd[p] >= 0:
                    ok = False
                    break
                k_fwd[p] = k
            else:
                if k_bwd[p] >= 0:
                    ok = False
                    break
                k_bwd[p] = k
                has_bwd[p] = True
        if ok and bool(np.all(k_fwd >= 0)):
            k_bwd = np.where(has_bwd, k_bwd, k_fwd)
            return list(k_indices), tp, tc, k_fwd, k_bwd, has_bwd
    ar = np.arange(int(nk), dtype=np.int32)
    return list(range(int(nk))), ar, np.zeros(int(nk), dtype=bool), ar, ar, np.zeros(int(nk), dtype=bool)


def _apply_trs_pair_mat(p_mat, is_c, ns: int):
    """Pointwise TRS image ``P_{-k}`` from ``P_k``: ``conj(P)`` (``ns=1``) or ``E conj(P) E^T`` (``ns=2, 4``)."""
    pc = jnp.conj(p_mat)
    if int(ns) == 1:
        return jnp.where(is_c, pc, p_mat)
    if int(ns) == 2:
        # p_mat: (2, si, 2, sj) -> eps @ conj(p_mat) @ eps^T
        p_t = jnp.stack((
            jnp.stack((pc[1, :, 1, :], -pc[1, :, 0, :]), axis=1),
            jnp.stack((-pc[0, :, 1, :], pc[0, :, 0, :]), axis=1),
        ), axis=0)
        return jnp.where(is_c, p_t, p_mat)
    if int(ns) == 4:
        # p_mat: (4, si, 4, sj) -> diag(eps, eps) @ conj(p_mat) @ diag(eps, eps)^T
        si, sj = p_mat.shape[1], p_mat.shape[3]
        flat = jnp.transpose(pc, (0, 2, 1, 3)).reshape(16, si, sj)
        perm = jnp.asarray(_TRS_ST_PERM_4, dtype=jnp.int32)
        sign = jnp.asarray(_TRS_ST_SIGN_4, dtype=jnp.float64)[:, None, None]
        p_t = jnp.transpose((jnp.take(flat, perm, axis=0) * sign).reshape(4, 4, si, sj), (0, 2, 1, 3))
        return jnp.where(is_c, p_t, p_mat)
    raise ValueError(f"_apply_trs_pair_mat supports ns in (1, 2, 4); got {ns}")


def _gram_program(mesh, left, right, n_log: int, ridge_rel: float | None = None, stream: bool = False,
                  *, has_vertex: bool = False):
    """``G + lam (n_q, N_pad, N_pad)`` at ``P(None, 'x', 'y')`` from replicated ``X`` (owners fallback / tests).

    ``ridge_rel`` is traced as a ``jnp.float64`` scalar operand (never in the cache key).  Passing a float
    binds it via :class:`_BoundScalarJit` onto the exact same cached executable for legacy callers.
    """
    key = ("gram", mesh, tuple(left), tuple(right), int(n_log), bool(stream), bool(has_vertex))
    if key not in _PROGRAMS:
        (l0, l1), (r0, r1) = left, right

        def _body(x, kq, qv, idx_x, idx_y, ridge_rel_d):
            lam = (ridge_rel_d / float(n_log)) * _trace_g(x, kq, left, right, q_vertex=qv)
            vi, vj = idx_x < n_log, idx_y < n_log
            xi = jnp.where(vi[None, None, None, :], x[..., jnp.minimum(idx_x, n_log - 1)], 0.0)
            xj = jnp.where(vj[None, None, None, :], x[..., jnp.minimum(idx_y, n_log - 1)], 0.0)
            eye = idx_x[:, None] == idx_y[None, :]
            diag = lambda lam_q: jnp.where(eye, jnp.where(vi, lam_q, 1.0)[:, None], 0.0).astype(x.dtype)
            ns_i = int(x.shape[2])
            si_i, sj_i = int(idx_x.shape[0]), int(idx_y.shape[0])
            if stream:
                def one_k(g_acc, a):
                    xi_l, xj_l, kp = a
                    al_k = jnp.einsum("msi,mtj->stij", jnp.conj(xi_l), xj_l).reshape(ns_i * ns_i, si_i, sj_i)

                    def one_q(q_args):
                        kp_q, v_q = q_args
                        ar_c = jnp.conj(
                            jnp.einsum("nsi,ntj->stij", jnp.conj(xi[kp_q, r0:r1]), xj[kp_q, r0:r1])
                        ).reshape(ns_i * ns_i, si_i, sj_i)
                        if qv is not None:
                            ar_c = _apply_vertex_pair_flat(ar_c, v_q, axis=0)
                        return jnp.sum(al_k * ar_c, axis=0)
                    q_in = (kp, qv) if qv is not None else (kp, jnp.zeros_like(kp))
                    return g_acc + lax.map(one_q, q_in), None
                g, _ = lax.scan(one_k, lax.map(diag, lam), (xi[:, l0:l1], xj[:, l0:l1], kq.T))
                return g
            ar_c_all = jnp.conj(lax.map(
                lambda a: jnp.einsum("nsi,ntj->stij", jnp.conj(a[0]), a[1]).reshape(ns_i * ns_i, si_i, sj_i),
                (xi[:, r0:r1], xj[:, r0:r1]),
            ))

            def one_k_kept(g_acc, a):
                xi_l, xj_l, kp = a
                al_k = jnp.einsum("msi,mtj->stij", jnp.conj(xi_l), xj_l).reshape(ns_i * ns_i, si_i, sj_i)

                def one_q(q_args):
                    kp_q, v_q = q_args
                    ar_c = ar_c_all[kp_q]
                    if qv is not None:
                        ar_c = _apply_vertex_pair_flat(ar_c, v_q, axis=0)
                    return jnp.sum(al_k * ar_c, axis=0)
                q_in = (kp, qv) if qv is not None else (kp, jnp.zeros_like(kp))
                return g_acc + lax.map(one_q, q_in), None
            g, _ = lax.scan(one_k_kept, lax.map(diag, lam), (xi[:, l0:l1], xj[:, l0:l1], kq.T))
            return g

        if has_vertex:
            def local(x, kq, qv, idx_x, idx_y, ridge_rel_d):
                return _body(x, kq, qv, idx_x, idx_y, ridge_rel_d)

            in_sp = (P(), P(), P(), P("x"), P("y"), P())
        else:
            def local(x, kq, idx_x, idx_y, ridge_rel_d):
                return _body(x, kq, None, idx_x, idx_y, ridge_rel_d)

            in_sp = (P(), P(), P("x"), P("y"), P())

        _PROGRAMS[key] = jax.jit(shard_map(local, mesh=mesh, in_specs=in_sp,
                                           out_specs=P(None, "x", "y"), check_vma=False))
    fn = _PROGRAMS[key]
    if ridge_rel is None:
        return fn
    return _BoundScalarJit(fn, mesh, ((np.float64, float(ridge_rel)),), n_base_args=5 if has_vertex else 4)


def _bucket_tile_limit(limit: int) -> int:
    """Snap a positive tile limit down to a power of 2 (aligned to 64 when >= 64) for stable cache keys."""
    lim = int(limit)
    if lim < 1:
        return 0
    if lim < 64:
        return 32 if lim >= 32 else (1 << (lim.bit_length() - 1))
    return 1 << (lim.bit_length() - 1)


def _tile_plan(li: int, lj: int, npk: int, nk: int, nq: int, nb: int, ns: int,
               room: float, *, scan_q: bool, has_v: bool = False, same_lr: bool = True) -> tuple[int, int] | None:
    """Bound live panels and tile temporaries separately from the required output face.

    Returned ``(si, sj)`` depends ONLY on ``(li, lj)`` and a power-of-2 bucketed limit,
    preventing cache-key thrashing across live allocator room fluctuations.
    """
    if not (math.isfinite(room) and room > 0.0):
        return None
    face = 16 * nq * li * lj
    cap = int(min(_MAX_TILE_BYTES, 0.15 * room, 0.50 * room - face))
    if cap <= 0:
        return None
    ns2 = ns * ns
    # Projector buffers + vertex scratch (4*nk when scan_q and has_v) + tile outputs + transpose partner.
    if scan_q:
        proj_mult = (2 * npk + (4 if has_v else 3) * nk) * ns2
    else:
        proj_mult = (npk + (2 if same_lr else 3) * nk) * ns2
    a = 16 * (proj_mult + 2 * nq + 4)
    b = 16 * (4 * npk * nb * ns)
    raw_limit = (math.isqrt(b * b + 4 * a * cap) - b) // (2 * a)
    limit = _bucket_tile_limit(raw_limit)
    if limit < 1:
        return None

    def extent(n: int) -> int:
        if n <= limit:
            return n
        align = 64 if limit >= 64 else (32 if limit >= 32 else 1)
        aligned = max(align, (limit // align) * align)
        count = -(-n // aligned)
        balanced = -(-n // count)
        snapped = -(-balanced // align) * align if align > 1 else balanced
        return min(aligned, snapped)

    return extent(li), extent(lj)


def gram_owner(mesh, left, right, n_log: int, x, t: dict, src: dict, ridge_d, *, room: float, stream: bool):
    """Return the owner face ``G_q + lambda_q I`` (Eq. 7) at ``P(None, 'x', 'y')`` before ``batch_layout``.

    ``x`` is replicated ``(nk, nb, ns, n_log)`` (scalar ``ns=1``, spinor ``ns=2``, or bispinor ``ns=4``).
    ``t`` and ``src`` are the existing q and orbital tables. ``ridge_d`` is the
    replicated relative ridge. ``room`` is the agreed live device room in bytes.
    """
    nk, nb, ns = map(int, x.shape[:3])
    n_pad = int(t["n_pad"])
    kq = np.asarray(t["kq_h"], dtype=np.int32)
    nq = int(len(kq))
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    li, lj = n_pad // px, n_pad // py
    left, right = tuple(int(v) for v in left), tuple(int(v) for v in right)

    has_v = bool(t.get("has_vertex", False)) and ns == 4
    qv_h = np.asarray(t["qv_h"], dtype=np.int32) if has_v else np.zeros(nq, dtype=np.int32)

    def original(*, force_stream: bool = False):
        use_stream = bool(stream) or bool(force_stream)
        if has_v:
            return _gram_program(mesh, left, right, n_log, stream=use_stream, has_vertex=True)(
                x, t["kq"], t["qv"], t["idx_x"], t["idx_y"], ridge_d)
        return _gram_program(mesh, left, right, n_log, stream=use_stream)(
            x, t["kq"], t["idx_x"], t["idx_y"], ridge_d)

    if ns not in (1, 2, 4) or nq < 1 or nk < 1:
        return original()

    _, parent, is_conj, fwd, _, _ = _trs_gram_schedule(
        nk, src["k_indices"], src.get("trs_parent_h"), src.get("trs_is_conj_h"))
    npk = len(fwd)
    same_lr = (left == right)
    scan_q = not (nq <= 8 and nk * nq <= 128)
    plan = _tile_plan(
        li, lj, npk, nk, nq, nb, ns, float(room),
        scan_q=scan_q, has_v=has_v, same_lr=same_lr,
    )
    if plan is None:
        return original(force_stream=True)
    si, sj = plan
    ni, nj = -(-li // si), -(-lj // sj)
    if ni * nj > 65536:
        return original(force_stream=True)

    parents = tuple(map(int, parent))
    conj_k = tuple(map(bool, is_conj))
    keep = tuple(map(int, fwd))
    # Single-node square mesh (P=1, 4): mirror lower->upper via fast intra-node NVLink ppermute.
    # Multi-node square/rect mesh (px >= 3, i.e. P=9, 16, 25, 36, ...): build upper locally
    # with zero cross-node ppermute inside lax.scan.
    triangular = (px == py and px <= 2 and ni > 1)
    if scan_q:
        table = None
        qv_table = None
        key = ("gram_owner_scan", mesh, left, right, int(n_log), n_pad, ns, nk, nq, parents, conj_k, keep, plan, has_v, triangular)
    else:
        table = tuple(tuple(map(int, row)) for row in kq)
        qv_table = tuple(map(int, qv_h)) if has_v else (0,) * nq
        key = ("gram_owner", mesh, left, right, int(n_log), n_pad, ns, table, qv_table, parents, conj_k, keep, plan, has_v, triangular)

    if key not in _PROGRAMS:
        offsets = np.asarray(
            [(min(i * si, li - si), min(j * sj, lj - sj))
             for i in range(ni) for j in range(i + 1 if triangular else nj)],
            dtype=np.int32,
        )
        same_lr = (left == right)
        separate_q = (not scan_q) and (nq > 1)
        ns2 = ns * ns

        def _body(values, kq_dev, qv_dev, idx_x, idx_y, ridge):
            lam = (ridge / float(n_log)) * _trace_g(values, kq_dev, left, right, q_vertex=qv_dev)
            rows = jnp.asarray(keep, dtype=jnp.int32)
            parents_j = jnp.asarray(parents, dtype=jnp.int32)
            conj_j = jnp.asarray(conj_k, dtype=jnp.bool_)

            if ns == 1:
                def panel(indices):
                    indices_safe = jnp.minimum(indices, n_log - 1)
                    x_rows = jnp.take(values, rows, axis=0)
                    px_v = jnp.take(x_rows[:, :, 0, :], indices_safe, axis=2)
                    return jnp.where((indices < n_log)[None, None, :], px_v, 0.0)

                def project(xi, xj, window):
                    lo, hi = window
                    return jnp.einsum("kmi,kmj->kij", jnp.conj(xi[:, lo:hi]), xj[:, lo:hi])

                def expand_tuple(p):
                    return tuple(jnp.conj(p[i]) if flip else p[i] for i, flip in zip(parents, conj_k))

                def expand_stack(p):
                    p_all = jnp.take(p, parents_j, axis=0)
                    return jnp.where(conj_j[:, None, None], jnp.conj(p_all), p_all)
            else:
                def panel(indices):
                    indices_safe = jnp.minimum(indices, n_log - 1)
                    x_rows = jnp.take(values, rows, axis=0)
                    px_v = jnp.take(x_rows, indices_safe, axis=3)
                    return jnp.where((indices < n_log)[None, None, None, :], px_v, 0.0)

                def project(xi, xj, window):
                    lo, hi = window
                    w_len = hi - lo
                    a = xi[:, lo:hi].reshape(npk, w_len, ns * si)
                    b = xj[:, lo:hi].reshape(npk, w_len, ns * sj)
                    # One batched cuBLAS ZGEMM across all TRS parents and all spinor components.
                    return jnp.einsum("kmi,kmj->kij", jnp.conj(a), b).reshape(npk, ns, si, ns, sj)

                def _flat_st(m):
                    return jnp.transpose(m, (0, 2, 1, 3)).reshape(ns2, si, sj)

                def expand_tuple(p):
                    return tuple(
                        _flat_st(_apply_trs_pair_mat(p[i], jnp.bool_(True), ns) if flip else p[i])
                        for i, flip in zip(parents, conj_k)
                    )

                def expand_stack(p):
                    pf = jnp.transpose(p, (0, 1, 3, 2, 4)).reshape(npk, ns2, si, sj)
                    p_all = jnp.take(pf, parents_j, axis=0)
                    pc = jnp.conj(p_all)
                    if ns == 2:
                        p_t = jnp.stack((pc[:, 3], -pc[:, 2], -pc[:, 1], pc[:, 0]), axis=1)
                    else:
                        perm = jnp.asarray(_TRS_ST_PERM_4, dtype=jnp.int32)
                        sign = jnp.asarray(_TRS_ST_SIGN_4, dtype=jnp.float64)[None, :, None, None]
                        p_t = jnp.take(pc, perm, axis=1) * sign
                    return jnp.where(conj_j[:, None, None, None], p_t, p_all)

            def one_tile(out, offset):
                i0, j0 = offset[0], offset[1]
                ii = lax.dynamic_slice_in_dim(idx_x, i0, si)
                jj = lax.dynamic_slice_in_dim(idx_y, j0, sj)
                xi, xj = panel(ii), panel(jj)
                diag = ii[:, None] == jj[None, :]

                if scan_q:
                    al_all = expand_stack(project(xi, xj, left))
                    ar_c_all = jnp.conj(al_all) if same_lr else jnp.conj(expand_stack(project(xi, xj, right)))

                    def one_q_scan(_, q_args):
                        kq_row, lam_q, v_q = q_args
                        diagonal = jnp.where(ii < n_log, lam_q, 1.0)
                        acc0 = jnp.where(diag, diagonal[:, None], 0.0).astype(values.dtype)
                        ar_q = jnp.take(ar_c_all, kq_row, axis=0)
                        if qv_dev is not None:
                            ar_q = _apply_vertex_pair_flat(ar_q, v_q, axis=1)
                        if ns == 1:
                            g_q = acc0 + jnp.sum(al_all * ar_q, axis=0)
                        else:
                            g_q = acc0 + jnp.sum(al_all * ar_q, axis=(0, 1))
                        return None, g_q

                    qv_scan = qv_dev if qv_dev is not None else jnp.zeros(kq_dev.shape[0], dtype=jnp.int32)
                    _, g = lax.scan(one_q_scan, None, (kq_dev, lam, qv_scan))
                else:
                    al = expand_tuple(project(xi, xj, left))
                    ar = al if same_lr else expand_tuple(project(xi, xj, right))
                    ar_c = tuple(jnp.conj(v) for v in ar)

                    def one_q(q, row, v_q):
                        diagonal = jnp.where(ii < n_log, lam[q], 1.0)
                        acc = jnp.where(diag, diagonal[:, None], 0.0).astype(values.dtype)
                        if ns == 1:
                            for k, kp in enumerate(row):
                                acc = acc + al[k] * ar_c[kp]
                        else:
                            for k, kp in enumerate(row):
                                ar_k = _apply_vertex_pair_flat(ar_c[kp], v_q, axis=0) if v_q else ar_c[kp]
                                acc = acc + jnp.sum(al[k] * ar_k, axis=0)
                        return acc

                    terms = [one_q(q, row, v_q) for q, (row, v_q) in enumerate(zip(table, qv_table))]
                    if separate_q:
                        # Prevent XLA from fusing multi-q outputs into one register-spilling loop.
                        parts = [lax.optimization_barrier(v[None]) for v in terms]
                        g = jnp.concatenate(parts, axis=0)
                    else:
                        g = terms[0][None]

                out = lax.dynamic_update_slice(out, g, (jnp.int32(0), i0, j0))
                if triangular:
                    # G[rx, ry][j, i] = conj(G[ry, rx][i, j]) for each q.
                    def write_upper(buf):
                        peer = to_transpose_partner(g, px)
                        upper = jnp.conj(jnp.swapaxes(peer, 1, 2))
                        return lax.dynamic_update_slice(buf, upper, (jnp.int32(0), j0, i0))

                    out = lax.cond(i0 > j0, write_upper, lambda buf: buf, out)
                return out, None

            out = jnp.zeros((nq, li, lj), dtype=values.dtype)
            # Keep constant offsets out of XLA's HloEvaluator when inner optimization_barrier is present.
            schedule = lax.optimization_barrier(jnp.asarray(offsets))
            return lax.scan(one_tile, out, schedule)[0]

        if has_v:
            def local(values, kq_dev, qv_dev, idx_x, idx_y, ridge):
                return _body(values, kq_dev, qv_dev, idx_x, idx_y, ridge)

            in_sp = (P(), P(), P(), P("x"), P("y"), P())
        else:
            def local(values, kq_dev, idx_x, idx_y, ridge):
                return _body(values, kq_dev, None, idx_x, idx_y, ridge)

            in_sp = (P(), P(), P("x"), P("y"), P())

        _PROGRAMS[key] = jax.jit(shard_map(
            local, mesh=mesh, in_specs=in_sp,
            out_specs=P(None, "x", "y"), check_vma=False))
    if has_v:
        return _PROGRAMS[key](x, t["kq"], t["qv"], t["idx_x"], t["idx_y"], ridge_d)
    return _PROGRAMS[key](x, t["kq"], t["idx_x"], t["idx_y"], ridge_d)
