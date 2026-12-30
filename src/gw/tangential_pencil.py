"""Resolvent-identity pencil columns for the tangential construction.

The even pencil in s = z**2 (W 18, W 19) and the ordered particle-hole pencil
(z sigma_3 - M) (W 25, W 26) of docs/theory/tangential-w-model.md. Every
[b, R, R] block is assembled on the x/y face through distrib_la.blocks; eager
concatenation and a + a^H of face-sharded operands come out replicated.
"""

from __future__ import annotations

from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
from distrib_la import (face_sharding, hermitian_block, hermitian_part,
                        join_columns, on_face)


def _matrix_layout(a, matrix_sharding):
    """Pin a known matrix intermediate only for an explicit execution layout.

    Local shard_map equations pass None. Distributed callers pass the full
    XY matrix layout; no array dtype or metadata heuristic selects it.
    """
    return a if matrix_sharding is None else jax.lax.with_sharding_constraint(a, matrix_sharding)


def _matrix_take_columns(a, order, matrix_sharding):
    """Per-parent columns, using the shared bounded permutation on a face."""
    if matrix_sharding is None:
        return jnp.take_along_axis(a, order[:, None, :], axis=-1)
    from common.staged_reshard import permute_sharded_axis
    return permute_sharded_axis(a, -1, order, matrix_sharding.mesh, matrix_sharding.spec)


def _adjoint(a):
    return jnp.conj(jnp.swapaxes(a, -1, -2))


# ---- the tile-interleaved block order of a face pencil ----
#
# A pencil axis is a run of logical blocks: the originals and mirrors of the finite
# states, then the k0 and k1 infinity directions; or the w and v halves of the paired
# basis. On a p x p face a matrix holds each axis in the tile-interleaved order: the
# axis block of rank row (or column) b is [piece b of block 1 | piece b of block 2 | ...],
# piece b being the block's b-th 1/p. Joining or splitting logical blocks along an axis
# is then every rank's own concatenation or slice of its tiles, and no byte moves; the
# paired-basis congruence pairs columns that sit on the same rank. With whole matrices
# (p = 1) the order is the plain concatenation, so one set of equations serves the
# q-local and the face routes. Every logical block is a multiple of p (round_tables
# rounds the extent to the carrier grain; the infinity width is a port carrier).
# Replicated per-column vectors (nodes, masks, inverse nodes) follow the same order
# (``join_vectors``, ``split_vectors``); a round's host tables enter it once
# (``interleave_tables``).


def tile_count(matrix_sharding):
    """p of the tile-interleaved order: 1 for whole matrices, the face's mesh side otherwise."""
    return 1 if matrix_sharding is None else int(matrix_sharding.mesh.shape['y'])


def on_tiles(fn, matrix_sharding, arrays, *, rows=(), cols=(), outputs=1):
    """``fn(*tiles, *row_pieces, *column_pieces)`` on every rank's tiles of face matrices
    [b, R, C]; ``rows``/``cols`` are replicated per-row/per-column vectors [b, R] / [b, C],
    each rank receiving its own pieces. Returns ``outputs`` face matrices."""
    from jax import shard_map
    from jax.sharding import PartitionSpec as P
    face, row, col = P(None, 'x', 'y'), P(None, 'x'), P(None, 'y')
    specs = (face,) * len(arrays) + (row,) * len(rows) + (col,) * len(cols)
    out = face if outputs == 1 else (face,) * outputs
    return shard_map(fn, mesh=matrix_sharding.mesh, in_specs=specs, out_specs=out,
                     check_vma=False)(*arrays, *rows, *cols)


def tile_join(arrays, axis, matrix_sharding):
    """Join matrix blocks along ``axis`` (-1 columns, -2 rows) in the tile-interleaved order:
    each rank concatenates its own tiles. Whole matrices: the plain concatenation."""
    if matrix_sharding is None:
        return jnp.concatenate(arrays, axis=axis)
    return on_tiles(lambda *t: jnp.concatenate(t, axis=axis), matrix_sharding, arrays)


def tile_split(a, sizes, axis, matrix_sharding):
    """The inverse of ``tile_join``: ``a``'s logical blocks of ``sizes`` along ``axis``."""
    p = tile_count(matrix_sharding)
    edges = np.concatenate(([0], np.cumsum([int(s) // p for s in sizes])))

    def pieces(t):
        return tuple(jax.lax.slice_in_dim(t, int(lo), int(hi), axis=axis) for lo, hi in zip(edges[:-1], edges[1:]))
    if matrix_sharding is None:
        return pieces(a)
    return on_tiles(pieces, matrix_sharding, (a,), outputs=len(sizes))


def tile_adjoint(a, matrix_sharding):
    """``a^H`` of a face matrix: the tile at the mirrored grid position, conjugate-transposed.
    On the square mesh that is one ``ppermute`` across the grid's diagonal (the tiles keep the
    tile-interleaved order, which rows and columns share)."""
    if matrix_sharding is None:
        return _adjoint(a)
    p = tile_count(matrix_sharding)
    across = tuple((x * p + y, y * p + x) for x in range(p) for y in range(p))
    return on_tiles(lambda t: _adjoint(jax.lax.ppermute(t, ('x', 'y'), perm=across)), matrix_sharding, (a,))


def tile_hermitian(a, matrix_sharding):
    """``(a + a^H) / 2`` on the face (``distrib_la.hermitian_part``'s arithmetic)."""
    if matrix_sharding is None:
        return hermitian_part(a)
    return (a + tile_adjoint(a, matrix_sharding)) * 0.5


def tile_block(rows, matrix_sharding):
    """The block matrix ``[[A, B, ...], [C, D, ...], ...]`` in the tile-interleaved order."""
    return tile_join([tile_join(row, -1, matrix_sharding) for row in rows], -2, matrix_sharding)


def join_vectors(vectors, p):
    """Replicated per-column vectors [..., s_i] joined in the tile-interleaved order of ``p``."""
    xp = np if all(isinstance(v, np.ndarray) for v in vectors) else jnp
    if p == 1:
        return xp.concatenate(vectors, axis=-1)
    lead = vectors[0].shape[:-1]
    parts = [v.reshape(*lead, p, v.shape[-1] // p) for v in vectors]
    return xp.concatenate(parts, axis=-1).reshape(*lead, -1)


def split_vectors(v, sizes, p):
    """The inverse of ``join_vectors``: ``v``'s logical blocks of ``sizes``."""
    edges = np.concatenate(([0], np.cumsum([int(s) // p for s in sizes])))
    lead = v.shape[:-1]
    pieces = v.reshape(*lead, p, v.shape[-1] // p)
    return tuple(pieces[..., int(lo):int(hi)].reshape(*lead, -1) for lo, hi in zip(edges[:-1], edges[1:]))


def interleave_tables(tables, p):
    """A round's ordered column tables (``round_tables``) in the face's tile-interleaved
    pencil order: ``order`` and ``points`` [P, F] are the originals and mirrors of the finite
    states (F/2 each), ``active`` [P, side] those and then the k0 and k1 infinity blocks."""
    if p == 1:
        return tables
    order, active = tables['order'], tables['active']
    half, n_inf = order.shape[-1] // 2, (active.shape[-1] - order.shape[-1]) // 2
    if half % p or n_inf % p:
        raise ValueError(f"GATE tangential_tile_order: got: finite half {half} and infinity width {n_inf}; "
                         f"want: multiples of the mesh side {p}; why: each rank's tile holds 1/p of every block")
    out = dict(tables)
    for key in ('order', 'points'):
        out[key] = join_vectors(split_vectors(tables[key], (half, half), 1), p)
    out['active'] = join_vectors(split_vectors(active, (half, half, n_inf, n_inf), 1), p)
    return out


def _scale_rows(s, g):
    return s[:, None, :] * g


def _subtract(x, y):
    return x - y


def _finite_phase_charge_contract(g_t, a_t, sa_r, sb_c, w_r):
    """Local finite phase-charge contraction ``sum_i w_i (Im(G) Re(H), Re(G) Im(H))`` without ``H_ff``."""
    s_avg = 0.5 * (sb_c[:, None, :] + jnp.conj(sa_r[:, :, None]))
    h_t = s_avg * g_t - a_t
    return (
        jnp.sum(w_r[:, :, None] * (g_t.imag * h_t.real), axis=-2),
        jnp.sum(w_r[:, :, None] * (g_t.real * h_t.imag), axis=-2),
    )


def _infinity_phase_charge_contract(gi_t, hi_t, w_c):
    """Local infinity phase-charge contraction via ``G_{i,F+k}=conj(gi_{k,i})``."""
    return (
        -jnp.sum(w_c[:, None, :] * (gi_t.imag * hi_t.real), axis=-1),
        -jnp.sum(w_c[:, None, :] * (gi_t.real * hi_t.imag), axis=-1),
    )


def _finite_phase_charge_contract_real_paired(g_t, a_t, sr_v, wr_v, pr_v, sc_v, wc_v, pc_v, w_r):
    b_dim, f_r, f_c = g_t.shape
    r2 = f_r // 2
    # H_sym = 0.5 * (G_sym @ S_R + S_R^T @ G_sym) - A_sym (purely local per 2x2 block!)
    gs = _apply_real_shift_right_tile(g_t, sc_v, wc_v, pc_v)
    stg = _apply_real_shift_left_tile(g_t, sr_v, -wr_v, pr_v)
    h_t = 0.5 * (gs + stg) - a_t
    g_p = g_t.reshape(b_dim, r2, 2, f_c)
    h_p = h_t.reshape(b_dim, r2, 2, f_c)
    w_p = w_r.reshape(b_dim, r2, 2)[:, :, 0][:, :, None]
    return (
        jnp.sum(w_p * g_p[:, :, 0, :] * h_p[:, :, 1, :], axis=-2),
        jnp.sum(w_p * g_p[:, :, 1, :] * h_p[:, :, 0, :], axis=-2),
    )


def _infinity_phase_charge_contract_real_paired(gi_t, hi_t, w_c):
    b_dim, r_loc, f_loc = gi_t.shape
    c2 = f_loc // 2
    gi_p = gi_t.reshape(b_dim, r_loc, c2, 2)
    hi_p = hi_t.reshape(b_dim, r_loc, c2, 2)
    w_p = w_c.reshape(b_dim, c2, 2)[:, :, 0][:, None, :]
    return (
        jnp.sum(w_p * gi_p[:, :, :, 0] * hi_p[:, :, :, 1], axis=-1),
        jnp.sum(w_p * gi_p[:, :, :, 1] * hi_p[:, :, :, 0], axis=-1),
    )


_PHASE_CHARGE_SPECS = {
    "finite": (_finite_phase_charge_contract, ("f", "f", "r", "c", "r"), "x", "y"),
    "infinity": (_infinity_phase_charge_contract, ("f", "f", "c"), "y", "x"),
    "finite_real": (
        _finite_phase_charge_contract_real_paired,
        ("f", "f", "r", "r", "r", "c", "c", "c", "r"),
        "x", "y",
    ),
    "infinity_real": (_infinity_phase_charge_contract_real_paired, ("f", "f", "c"), "y", "x"),
}


@lru_cache(maxsize=32)
def _phase_charge_reduce_program(mesh, kind: str):
    """Cached ``shard_map`` wrapper for finite/infinity (complex or real-paired) phase-charge sums."""
    from jax import shard_map
    from jax.sharding import NamedSharding, PartitionSpec as P
    from lxkit import ordered_psum
    spec_map = {"f": P(None, "x", "y"), "r": P(None, "x"), "c": P(None, "y")}
    rep = P()
    rep_sh = NamedSharding(mesh, rep)
    contract_fn, spec_keys, sum_ax, gather_ax = _PHASE_CHARGE_SPECS[kind]
    in_specs = tuple(spec_map[k] for k in spec_keys)

    def _sharded(*args):
        im_re_loc, re_im_loc = contract_fn(*args)
        im_re_r = ordered_psum(im_re_loc, sum_ax)
        re_im_r = ordered_psum(re_im_loc, sum_ax)
        ax = im_re_r.ndim - 1
        return (
            jax.lax.all_gather(im_re_r, gather_ax, axis=ax, tiled=True),
            jax.lax.all_gather(re_im_r, gather_ax, axis=ax, tiled=True),
        )

    return jax.jit(
        shard_map(_sharded, mesh=mesh, in_specs=in_specs, out_specs=(rep, rep), check_vma=False),
        out_shardings=(rep_sh, rep_sh),
    )


def _run_phase_charge(kind: str, *args, matrix_sharding=None):
    if matrix_sharding is not None:
        return _phase_charge_reduce_program(matrix_sharding.mesh, kind)(*args)
    return _PHASE_CHARGE_SPECS[kind][0](*args)


@lru_cache(maxsize=16)
def _col_norm2_face_program(mesh):
    """Deterministic ``||Q_j||_2^2`` as replicated ``float64 [b, F]`` for FACE ``P(None,'x','y')``."""
    from jax import shard_map
    from jax.sharding import NamedSharding, PartitionSpec as P
    from lxkit import ordered_psum
    face, rep = P(None, "x", "y"), P()
    rep_sh = NamedSharding(mesh, rep)

    def _loc(q_t):
        sq = (
            q_t.real * q_t.real + q_t.imag * q_t.imag
            if jnp.iscomplexobj(q_t)
            else q_t * q_t
        )
        loc = jnp.sum(sq, axis=-2)
        red = ordered_psum(loc, "x")
        red_t = jnp.swapaxes(red, 0, red.ndim - 1)
        gath_t = jax.lax.all_gather(red_t, "y", axis=0, tiled=True)
        return jnp.swapaxes(gath_t, 0, gath_t.ndim - 1)

    return jax.jit(
        shard_map(_loc, mesh=mesh, in_specs=face, out_specs=rep, check_vma=False),
        out_shardings=rep_sh,
    )


def col_norm2(q, *, matrix_sharding=None):
    """Exact squared column norms ``||Q_j||_2^2`` as ``float64 [b, F]`` (deterministic on FACE)."""
    from jax.sharding import NamedSharding
    sh = matrix_sharding if isinstance(matrix_sharding, NamedSharding) else face_sharding(q)
    if (isinstance(sh, NamedSharding) and int(getattr(q, "ndim", 0)) == 3
            and tuple(sh.spec) == (None, "x", "y") and int(sh.mesh.size) > 1):
        px, py = int(sh.mesh.shape["x"]), int(sh.mesh.shape["y"])
        if int(q.shape[-2]) % px == 0 and int(q.shape[-1]) % py == 0:
            return _col_norm2_face_program(sh.mesh)(q)
    if jnp.iscomplexobj(q):
        return jnp.sum(q.real * q.real + q.imag * q.imag, axis=-2)
    return jnp.sum(q * q, axis=-2)


@lru_cache(maxsize=16)
def _col_inner_face_program(mesh):
    from jax import shard_map
    from jax.sharding import NamedSharding, PartitionSpec as P
    from lxkit import ordered_psum
    face, rep = P(None, "x", "y"), P()
    rep_sh = NamedSharding(mesh, rep)

    def _loc(l_t, r_t):
        loc = jnp.sum(jnp.conj(l_t) * r_t, axis=-2)
        red = ordered_psum(loc, "x")
        return jax.lax.all_gather(red, "y", axis=red.ndim - 1, tiled=True)

    return jax.jit(
        shard_map(_loc, mesh=mesh, in_specs=(face, face), out_specs=rep, check_vma=False),
        out_shardings=rep_sh,
    )


def pencil_h_diagonal(g_diag, s, q_f, o_f, qi=None, m3qi=None, *, matrix_sharding=None):
    """Compute ``diag(H)`` in ``O(n R)`` without materializing the ``R x R`` matrix ``H``.

    Finite columns use ``Re(s_j * diag(G)_j - O_f[:, j]^H Q_f[:, j])``; infinity columns
    (when ``qi`` and ``m3qi`` are provided) use ``Re(2 * Q_inf[:, k]^H (M_3 Q_inf)[:, k])``.
    """
    n_fin = int(q_f.shape[-1])
    s_b = jnp.broadcast_to(s, (q_f.shape[0], n_fin))

    def _col_inner(left, right):
        if matrix_sharding is not None:
            return _col_inner_face_program(matrix_sharding.mesh)(left, right)
        return jnp.sum(jnp.conj(left) * right, axis=-2)

    oq_diag = _col_inner(o_f, q_f)
    h_fin = jnp.real(s_b * g_diag[:, :n_fin] - oq_diag)
    if qi is None or m3qi is None or int(qi.shape[-1]) == 0:
        return h_fin
    h_inf = jnp.real(2.0 * _col_inner(qi, m3qi))
    return jnp.concatenate((h_fin, h_inf), axis=-1)


def finite_pencil_column(left, right, *, matmul, matrix_sharding=None, need_h: bool = True,
                         phase_weights=None):
    """Form one block column of the resolvent-identity pencil.

    Parameters
    ----------
    left : tuple
        ``(s, Q, O)`` with s [R] or [b,R] in Ry**2, Q/O [b,n,R] complex128
        face tiles and O_a = W(s_a) Q_a. Repeated entries of s label
        separate tangential columns, including conjugate and role states.
    right : tuple
        ``(s_b, Q_b, O_b, D_b)`` with panels [b,n,r] in the same layout,
        s_b scalar or [b,r], O_b = W(s_b) Q_b and D_b = dW(s_b)/ds Q_b.
    matmul : callable
        Resolved service GEMM; accepts ``transa='C'`` for the adjoint.
    need_h : bool, optional
        When ``True`` (default), materializes and returns ``(g, h)``. When
        ``False``, avoids allocating ``h`` (returning ``(g, phase_terms)`` when
        ``phase_weights`` is supplied, else ``(g, None)``).

    Returns
    -------
    g, h : arrays (or ``g, phase_terms_or_none`` when ``need_h=False``)
        [b,R,r] complex128 face tiles. They are X.H X and X.H T X
        blocks for X_b = (s_b-T)^-1 b.H Q_b (algorithm guide, section 4).
    """
    sa, qa, oa = left
    sb, qb, ob, db = right
    a = matmul(oa, qb, transa="C")
    # Production assembles the complete square finite block with shared
    # panels. For distinct left/right blocks the second product is needed.
    shared = qa is qb and oa is ob
    b = None if shared else matmul(qa, ob, transa="C")
    derivative = matmul(qa, db, transa="C")
    sa = jnp.broadcast_to(sa, (qa.shape[0], qa.shape[-1]))
    sb = jnp.broadcast_to(sb, (qb.shape[0], qb.shape[-1]))
    # On the face the [b,R,r] intermediates (denominator, confluent mask, a - a^H)
    # stay per-rank tiles; eager broadcasting of the replicated supports and
    # a - a^H would replicate them. Multiply and subtract stay separate programs.
    face = face_sharding(a)
    g = _matrix_layout(on_face(_finite_column_g, face, a, b, derivative, sa, sb), matrix_sharding)
    if not need_h:
        if phase_weights is None:
            return g, None
        mesh = None if matrix_sharding is None else matrix_sharding.mesh
        g_sym = _matrix_layout(hermitian_part(g, mesh=mesh), matrix_sharding)
        a_sym = _matrix_layout(hermitian_part(a, mesh=mesh), matrix_sharding)
        phase_f = _run_phase_charge(
            "finite", g_sym, a_sym, sa, sb, phase_weights, matrix_sharding=matrix_sharding,
        )
        return g_sym, phase_f
    return g, _matrix_layout(on_face(_subtract, face, on_face(_scale_rows, face, sb, g), a), matrix_sharding)


def _finite_column_g(a, b, derivative, sa, sb):
    """G block of one resolvent-identity column; b = a^H when None (shared panels)."""
    b = _adjoint(a) if b is None else b
    denominator = sb[:, None, :] - jnp.conj(sa[:, :, None])
    # This is the inherited floating-point equality test for confluent s,
    # not a physical support-merging tolerance. Roles are never merged.
    scale = jnp.maximum(1.0, jnp.maximum(jnp.abs(sa[:, :, None]),
                                        jnp.abs(sb[:, None, :])))
    confluent = jnp.abs(denominator) <= 8 * jnp.finfo(jnp.float64).eps * scale
    safe = jnp.where(confluent, 1.0 + 0j, denominator)
    return jnp.where(confluent, -derivative, (a - b) / safe)


def infinity_pencil_column(finite, infinity, *, matmul, need_h: bool = True,
                           phase_weights=None, matrix_sharding=None, real_shift=None):
    """Form infinity rows using physical M1 and M3 (guide section 4).

    ``finite=(s,Q,O)`` carries [R] or [b,R], [b,n,R], [b,n,R].
    ``infinity=(Q_inf,M1_Q_inf,M3_Q_inf)`` carries three [b,n,r_inf]
    complex128 face panels. Returns G_inf,finite, H_inf,finite,
    G_inf,inf, H_inf,inf and O_inf (with ``H_inf,finite=phase_i_or_none`` and
    ``H_inf,inf=None`` when ``need_h=False``). No full moment matrix is retained.
    """
    s, q, output = finite
    qi, m1qi, m3qi = infinity
    gi = matmul(qi, output, transa="C")
    gii = 2 * matmul(qi, m1qi, transa="C")
    oi = 2 * m1qi
    if not need_h and phase_weights is None:
        return gi, None, gii, None, oi
    if real_shift is not None:
        sigma, omega, pair = real_shift
        hi = (
            apply_real_shift_right(gi, sigma, omega, pair, matrix_sharding=matrix_sharding)
            - 2.0 * matmul(m1qi, q, transa="C")
        )
    else:
        s = jnp.broadcast_to(s, (q.shape[0], q.shape[-1]))
        hi = gi * s[:, None, :] - 2 * matmul(m1qi, q, transa="C")
    if not need_h:
        kind = "infinity_real" if real_shift is not None else "infinity"
        phase_i = _run_phase_charge(kind, gi, hi, phase_weights, matrix_sharding=matrix_sharding)
        return gi, phase_i, gii, None, oi
    hii = 2 * matmul(qi, m3qi, transa="C")
    return gi, hi, gii, hii, oi


def _finalize_even_pencil(
    g_ff, h_or_phase_f, finite, infinity, *,
    matmul, need_h: bool, phase_weights, matrix_sharding,
    real_shift=None, h_meta_extra: dict, q_norm2=None,
):
    """Append infinity columns, symmetrize G/(H or implicit h_meta), and join O."""
    _, q, output = finite
    gi, hi, gii, hii, oi = infinity_pencil_column(
        finite, infinity, matmul=matmul, need_h=bool(need_h),
        phase_weights=phase_weights, matrix_sharding=matrix_sharding,
        real_shift=real_shift,
    )
    mesh = None if matrix_sharding is None else matrix_sharding.mesh
    # Face blocks: eager concatenation with the adjoint (y/x) infinity rows and eager
    # a + a^H would return a replicated [b,side,side] G and H on every rank.
    g_full = _matrix_layout(hermitian_block(g_ff, gi, gii), matrix_sharding)
    g_full = _matrix_layout(hermitian_part(g_full, mesh=mesh), matrix_sharding)
    o_full = _matrix_layout(join_columns(output, oi), matrix_sharding)
    if not need_h:
        qi, _, m3qi = infinity
        h_meta = dict(
            _implicit_h=True,
            q_f=_matrix_layout(q, matrix_sharding),
            qi=_matrix_layout(qi, matrix_sharding),
            m3qi=_matrix_layout(m3qi, matrix_sharding),
            **h_meta_extra,
        )
        if phase_weights is not None:
            h_meta["phase_terms"] = (
                jnp.concatenate((h_or_phase_f[0], hi[0]), axis=-1),
                jnp.concatenate((h_or_phase_f[1], hi[1]), axis=-1),
            )
            h_meta["q_norm2"] = (
                col_norm2(q, matrix_sharding=matrix_sharding)
                if q_norm2 is None else q_norm2
            )
        return g_full, h_meta, o_full
    h_full = _matrix_layout(hermitian_block(h_or_phase_f, hi, hii), matrix_sharding)
    h_full = _matrix_layout(hermitian_part(h_full, mesh=mesh), matrix_sharding)
    return g_full, h_full, o_full


def assemble_tangential_pencil(states, infinity, *, matmul, need_h: bool = True,
                               phase_weights=None, matrix_sharding=None, q_norm2=None):
    """Assemble G, H and O from bounded-sample action panels.

    ``states`` is an ordered sequence of ``(s,Q,WQ,dWQ)`` tuples, where
    s is scalar or [b,r_a] Ry**2; panels are complex128 [b,n,r_a] face tiles.
    Each state preserves its own role, even when samples are shared.
    ``infinity`` contains Q_inf, M1 Q_inf, M3 Q_inf [b,n,r_inf].
    Only narrow panels and the dense pencil are resident here; full W
    samples must already have been released by their bounded producer.

    When ``need_h=False``, skips materializing the ``R x R`` matrix ``H`` and
    returns ``(G, h_meta, O)`` where ``h_meta`` carries only the narrow panels
    ``(q_f, points, qi, m3qi)`` (and ``phase_terms`` / ``q_norm2`` if
    ``phase_weights`` is supplied for ``density_gram=True``) needed to project
    ``H_Z = Z_s^H H Z_s`` directly inside :func:`gw.tangential_reduction.even_keep_stage`.
    """
    s, q, output, derivative = _concat_ordered_states(states, None)
    finite = (s, q, output)
    # All finite columns share three products. The confluent derivative and
    # support coordinates remain column-specific, including repeated roles.
    g, h = finite_pencil_column(
        finite, (s, q, output, derivative), matmul=matmul,
        matrix_sharding=matrix_sharding, need_h=bool(need_h),
        phase_weights=phase_weights,
    )
    return _finalize_even_pencil(
        g, h, finite, infinity, matmul=matmul, need_h=bool(need_h),
        phase_weights=phase_weights, matrix_sharding=matrix_sharding,
        h_meta_extra=dict(points=s), q_norm2=q_norm2,
    )


# ---- Real float64 unitary pairing for TRS-even TRIM q = -q (Speedup #11) ----


def _interleave_real_pair_tile(x):
    """Map complex tile ``[b, n, w]`` to float64 ``[b, n, 2*w]`` with adjacent ``(sqrt(2) Re, sqrt(2) Im)``."""
    s2 = jnp.asarray(np.sqrt(2.0), dtype=jnp.float64)
    re = jnp.real(x).astype(jnp.float64) * s2
    im = jnp.imag(x).astype(jnp.float64) * s2
    return jnp.stack((re, im), axis=-1).reshape(x.shape[:-1] + (2 * int(x.shape[-1]),))


@lru_cache(maxsize=16)
def _interleave_face_program(matrix_sharding):
    return jax.jit(lambda x: on_tiles(_interleave_real_pair_tile, matrix_sharding, (x,)),
                   out_shardings=matrix_sharding)


def interleave_real_pair(x, *, matrix_sharding=None):
    """Apply unitary pairing ``(X, X*) P = (sqrt(2) Re X, sqrt(2) Im X)`` as adjacent pairs.

    Preserves the ``P(None, 'x', 'y')`` face layout with zero inter-rank communication:
    each rank interleaves its own local columns so every ``(2k, 2k+1)`` pair stays local.
    """
    if matrix_sharding is None:
        return _interleave_real_pair_tile(x)
    return _interleave_face_program(matrix_sharding)(x)


def _apply_real_shift_right_tile(m, sigma, omega, pair):
    """Right-multiply ``m [b, R, F]`` by block-diagonal ``S_R`` (2x2 ``[[s, w], [-w, s]]`` on pairs)."""
    b_dim, r_dim, f_dim = m.shape
    c2 = f_dim // 2
    m2 = m.reshape(b_dim, r_dim, c2, 2)
    sc = sigma.reshape(b_dim, c2, 2)
    wc = omega.reshape(b_dim, c2, 2)
    pc = pair.reshape(b_dim, c2, 2)[:, :, 0][:, None, :]
    m0, m1 = m2[:, :, :, 0], m2[:, :, :, 1]
    s0, s1 = sc[:, None, :, 0], sc[:, None, :, 1]
    w0 = wc[:, None, :, 0]
    out0 = jnp.where(pc, s0 * m0 - w0 * m1, s0 * m0)
    out1 = jnp.where(pc, w0 * m0 + s0 * m1, s1 * m1)
    return jnp.stack((out0, out1), axis=-1).reshape(b_dim, r_dim, f_dim)


def _apply_real_shift_left_tile(z, sigma, omega, pair):
    """Left-multiply ``z [b, F, W]`` by block-diagonal ``S_R`` (2x2 ``[[s, w], [-w, s]]`` on pairs)."""
    b_dim, f_dim, w_dim = z.shape
    r2 = f_dim // 2
    z2 = z.reshape(b_dim, r2, 2, w_dim)
    sr = sigma.reshape(b_dim, r2, 2)
    wr = omega.reshape(b_dim, r2, 2)
    pr = pair.reshape(b_dim, r2, 2)[:, :, 0][:, :, None]
    z0, z1 = z2[:, :, 0, :], z2[:, :, 1, :]
    s0, s1 = sr[:, :, 0][:, :, None], sr[:, :, 1][:, :, None]
    w0 = wr[:, :, 0][:, :, None]
    out0 = jnp.where(pr, s0 * z0 + w0 * z1, s0 * z0)
    out1 = jnp.where(pr, -w0 * z0 + s0 * z1, s1 * z1)
    return jnp.stack((out0, out1), axis=2).reshape(b_dim, f_dim, w_dim)


def apply_real_shift_right(m, sigma, omega, pair, *, matrix_sharding=None):
    """Compute ``m @ S_R`` in pure ``float64`` on whole matrices or ``P(None, 'x', 'y')`` face tiles."""
    if matrix_sharding is None:
        return _apply_real_shift_right_tile(m, sigma, omega, pair)
    return on_tiles(_apply_real_shift_right_tile, matrix_sharding, (m,), cols=(sigma, omega, pair))


def apply_real_shift_left(z_f, sigma, omega, pair, *, matrix_sharding=None):
    """Compute ``S_R @ z_f`` in pure ``float64`` on whole matrices or ``P(None, 'x', 'y')`` face tiles."""
    if matrix_sharding is None:
        return _apply_real_shift_left_tile(z_f, sigma, omega, pair)
    return on_tiles(_apply_real_shift_left_tile, matrix_sharding, (z_f,), rows=(sigma, omega, pair))


def _finite_column_g_real_paired_tile(a, b, derivative, sigma_r, omega_r, pair_r,
                                      sigma_c, omega_c, pair_c):
    """Pure ``float64`` Sylvester solver for ``G_R_ff = P^H G_C_ff P`` on local ``(2k, 2k+1)`` tiles.

    Solves ``G_R S_R - S_R^T G_R = A_R - A_R^T`` (using ``-Q_R^T D_R`` on confluent blocks)
    across all 4 micro-block combinations (real-real, real-pair, pair-real, pair-pair) with
    zero ``complex128`` temporaries.
    """
    b_dim, f_r, f_c = a.shape
    r2, c2 = f_r // 2, f_c // 2
    da = (a - b).reshape(b_dim, r2, 2, c2, 2)
    d = derivative.reshape(b_dim, r2, 2, c2, 2)
    da00, da01 = da[:, :, 0, :, 0], da[:, :, 0, :, 1]
    da10, da11 = da[:, :, 1, :, 0], da[:, :, 1, :, 1]
    d00, d01 = d[:, :, 0, :, 0], d[:, :, 0, :, 1]
    d10, d11 = d[:, :, 1, :, 0], d[:, :, 1, :, 1]

    sr = sigma_r.reshape(b_dim, r2, 2)
    wr = omega_r.reshape(b_dim, r2, 2)
    pr = pair_r.reshape(b_dim, r2, 2)[:, :, 0][:, :, None]
    sc = sigma_c.reshape(b_dim, c2, 2)
    wc = omega_c.reshape(b_dim, c2, 2)
    pc = pair_c.reshape(b_dim, c2, 2)[:, :, 0][:, None, :]

    eps8 = 8.0 * float(jnp.finfo(jnp.float64).eps)

    # Case 1: RR (real row, real col)
    den_rr = sc[:, None, None, :, :] - sr[:, :, :, None, None]
    scale_rr = jnp.maximum(
        1.0,
        jnp.maximum(jnp.abs(sr[:, :, :, None, None]), jnp.abs(sc[:, None, None, :, :])),
    )
    conf_rr = jnp.abs(den_rr) <= eps8 * scale_rr
    safe_rr = jnp.where(conf_rr, 1.0, den_rr)
    g_rr = jnp.where(conf_rr, -d, da / safe_rr)
    g_rr00, g_rr01 = g_rr[:, :, 0, :, 0], g_rr[:, :, 0, :, 1]
    g_rr10, g_rr11 = g_rr[:, :, 1, :, 0], g_rr[:, :, 1, :, 1]

    # Case 2: RC (real row, complex pair col)
    sc0 = sc[:, None, :, 0]
    wc0 = wc[:, None, :, 0]
    sr0 = sr[:, :, 0][:, :, None]
    sr1 = sr[:, :, 1][:, :, None]
    d_rc0, d_rc1 = sc0 - sr0, sc0 - sr1
    den_rc0 = d_rc0 * d_rc0 + wc0 * wc0
    den_rc1 = d_rc1 * d_rc1 + wc0 * wc0
    s_rc0 = jnp.where(den_rc0 > 0.0, den_rc0, 1.0)
    s_rc1 = jnp.where(den_rc1 > 0.0, den_rc1, 1.0)
    g_rc00 = (d_rc0 * da00 + wc0 * da01) / s_rc0
    g_rc01 = (-wc0 * da00 + d_rc0 * da01) / s_rc0
    g_rc10 = (d_rc1 * da10 + wc0 * da11) / s_rc1
    g_rc11 = (-wc0 * da10 + d_rc1 * da11) / s_rc1

    # Case 3: CR (complex pair row, real col)
    wr0 = wr[:, :, 0][:, :, None]
    sc_0, sc_1 = sc[:, None, :, 0], sc[:, None, :, 1]
    d_cr0, d_cr1 = sc_0 - sr0, sc_1 - sr0
    den_cr0 = d_cr0 * d_cr0 + wr0 * wr0
    den_cr1 = d_cr1 * d_cr1 + wr0 * wr0
    s_cr0 = jnp.where(den_cr0 > 0.0, den_cr0, 1.0)
    s_cr1 = jnp.where(den_cr1 > 0.0, den_cr1, 1.0)
    g_cr00 = (d_cr0 * da00 - wr0 * da10) / s_cr0
    g_cr10 = (wr0 * da00 + d_cr0 * da10) / s_cr0
    g_cr01 = (d_cr1 * da01 - wr0 * da11) / s_cr1
    g_cr11 = (wr0 * da01 + d_cr1 * da11) / s_cr1

    # Case 4: CC (complex pair row, complex pair col)
    u_da_r, u_da_i = 0.5 * (da00 + da11), 0.5 * (da01 - da10)
    v_da_r, v_da_i = 0.5 * (da00 - da11), -0.5 * (da01 + da10)
    u_d_r, u_d_i = 0.5 * (d00 + d11), 0.5 * (d01 - d10)
    v_d_r, v_d_i = 0.5 * (d00 - d11), -0.5 * (d01 + d10)

    dsig = sc0 - sr0
    du_i = wc0 + wr0
    dv_i = wr0 - wc0
    du_n2 = dsig * dsig + du_i * du_i
    dv_n2 = dsig * dsig + dv_i * dv_i
    scale_cc = jnp.maximum(1.0, jnp.maximum(jnp.hypot(sr0, wr0), jnp.hypot(sc0, wc0)))
    thresh_cc = eps8 * scale_cc
    conf_u = du_n2 <= thresh_cc * thresh_cc
    conf_v = dv_n2 <= thresh_cc * thresh_cc
    safe_u = jnp.where(conf_u, 1.0, du_n2)
    safe_v = jnp.where(conf_v, 1.0, dv_n2)
    u_r = jnp.where(conf_u, -u_d_r, (u_da_r * dsig + u_da_i * du_i) / safe_u)
    u_i = jnp.where(conf_u, -u_d_i, (u_da_i * dsig - u_da_r * du_i) / safe_u)
    v_r = jnp.where(conf_v, -v_d_r, (v_da_r * dsig + v_da_i * dv_i) / safe_v)
    v_i = jnp.where(conf_v, -v_d_i, (v_da_i * dsig - v_da_r * dv_i) / safe_v)
    g_cc00, g_cc01 = u_r + v_r, u_i - v_i
    g_cc10, g_cc11 = -u_i - v_i, u_r - v_r

    is_cc = pr & pc
    is_rc = (~pr) & pc
    is_cr = pr & (~pc)

    def _sel(rr, rc, cr, cc):
        return jnp.where(is_cc, cc, jnp.where(is_rc, rc, jnp.where(is_cr, cr, rr)))

    g00 = _sel(g_rr00, g_rc00, g_cr00, g_cc00)
    g01 = _sel(g_rr01, g_rc01, g_cr01, g_cc01)
    g10 = _sel(g_rr10, g_rc10, g_cr10, g_cc10)
    g11 = _sel(g_rr11, g_rc11, g_cr11, g_cc11)
    top = jnp.stack((g00, g01), axis=-1)
    bot = jnp.stack((g10, g11), axis=-1)
    return jnp.stack((top, bot), axis=2).reshape(b_dim, f_r, f_c)


def pair_real_state_blocks(
    states, *, matrix_sharding=None, counts=None, widths=None, to_real=None, consume=False,
):
    """Validate conjugate pairs and convert complex states to ordered ``float64`` blocks.

    Complex conjugate pairs ``(s, s*)`` are interleaved via :func:`interleave_real_pair`
    and placed first, followed by real-axis states projected via ``to_real``. Returns a
    list of ``(orig_idx, sigma, omega, is_pair, (s0, q, o, d), orig_w, new_w)`` entries.
    ``consume`` deletes each pair's complex panels once they are interleaved.
    """
    real_fn = to_real or (lambda a: _matrix_layout(jnp.real(a).astype(jnp.float64), matrix_sharding))
    pair_entries, real_entries = [], []
    idx = 0
    while idx < len(states):
        s0_raw, q0, o0, d0 = states[idx]
        w0 = int(q0.shape[-1]) if widths is None else int(widths[idx])
        s0 = complex(np.asarray(s0_raw).flat[0])
        if abs(s0.imag) > 0.0:
            if idx + 1 >= len(states):
                raise ValueError("GATE tangential_real_pair: unpaired complex line state")
            s1_raw, q1, _, _ = states[idx + 1]
            s1 = complex(np.asarray(s1_raw).flat[0])
            w1 = int(q1.shape[-1]) if widths is None else int(widths[idx + 1])
            if (abs(s1 - s0.conjugate()) > 1e-12 * max(1.0, abs(s0))
                    or w1 != w0
                    or (counts is not None and not np.array_equal(counts[:, idx], counts[:, idx + 1]))):
                raise ValueError(
                    "GATE tangential_real_pair: complex line state must be paired with its exact conjugate"
                )
            panels = tuple(interleave_real_pair(a, matrix_sharding=matrix_sharding) for a in (q0, o0, d0))
            if consume:
                from common.host_spill import safe_delete
                jax.block_until_ready(panels)
                safe_delete(q0, o0, d0)
            pair_entries.append((idx, float(s0.real), float(s0.imag), True, (s0, *panels), w0, 2 * w0))
            idx += 2
        else:
            panels = tuple(real_fn(a) for a in (q0, o0, d0))
            real_entries.append((idx, float(s0.real), 0.0, False, (s0, *panels), w0, w0))
            idx += 1
    return pair_entries + real_entries


def real_pair_states(states, active_finite=None, *, matrix_sharding=None):
    """Convert TRS-even TRIM complex states into strictly ``float64`` real-paired panels.

    ``states`` is a sequence of ``(s, Q, O, D)`` where each complex support ``s``
    (``s.imag != 0``) is immediately followed by its conjugate state
    ``(conj(s), conj(Q), conj(O), conj(D))``, and real-axis supports (``s.imag == 0``)
    have real ``(Q, O, D)``. Complex pairs are placed first as adjacent ``(2k, 2k+1)``
    real/imag columns (with ``sqrt(2)`` unitary scaling), followed by real-axis columns,
    padded if needed so ``F % (2 * p) == 0`` (every ``2x2`` micro-pair stays rank-local).

    Returns ``(q_r, o_r, d_r, sigma, omega, pair, active_r)`` with ``float64`` panels.
    """
    p = tile_count(matrix_sharding)
    b_dim = int(states[0][1].shape[0])
    n_out = int(states[0][1].shape[1])
    orig_offsets = np.concatenate(([0], np.cumsum([int(st[1].shape[-1]) for st in states])))
    blocks = pair_real_state_blocks(states, matrix_sharding=matrix_sharding)

    all_q = [blk[4][1] for blk in blocks]
    all_o = [blk[4][2] for blk in blocks]
    all_d = [blk[4][3] for blk in blocks]
    all_sig = [jnp.full((b_dim, blk[6]), blk[1], dtype=jnp.float64) for blk in blocks]
    all_omg = [jnp.full((b_dim, blk[6]), blk[2], dtype=jnp.float64) for blk in blocks]
    all_flg = [jnp.full((b_dim, blk[6]), blk[3], dtype=jnp.bool_) for blk in blocks]
    all_act = []
    if active_finite is not None:
        for orig_idx, _, _, is_p, _, orig_w, _ in blocks:
            lo = int(orig_offsets[orig_idx])
            a_slice = active_finite[:, lo:lo + orig_w]
            all_act.append(jnp.repeat(a_slice, 2, axis=-1) if is_p else a_slice)

    total_f = sum(int(a.shape[-1]) for a in all_q)
    rem = total_f % (2 * p)
    if rem:
        pad_w = (2 * p) - rem
        z_pad = _matrix_layout(jnp.zeros((b_dim, n_out, pad_w), dtype=jnp.float64), matrix_sharding)
        all_q.append(z_pad)
        all_o.append(z_pad)
        all_d.append(z_pad)
        all_sig.append(jnp.zeros((b_dim, pad_w), dtype=jnp.float64))
        all_omg.append(jnp.zeros((b_dim, pad_w), dtype=jnp.float64))
        all_flg.append(jnp.zeros((b_dim, pad_w), dtype=jnp.bool_))
        if active_finite is not None:
            all_act.append(jnp.zeros((b_dim, pad_w), dtype=jnp.bool_))

    q_r = _matrix_layout(jnp.concatenate(all_q, axis=-1), matrix_sharding)
    o_r = _matrix_layout(jnp.concatenate(all_o, axis=-1), matrix_sharding)
    d_r = _matrix_layout(jnp.concatenate(all_d, axis=-1), matrix_sharding)
    sigma = jnp.concatenate(all_sig, axis=-1)
    omega = jnp.concatenate(all_omg, axis=-1)
    pair = jnp.concatenate(all_flg, axis=-1)
    active_r = None if active_finite is None else jnp.concatenate(all_act, axis=-1)
    return q_r, o_r, d_r, sigma, omega, pair, active_r


def assemble_tangential_pencil_real_paired(
    q_r,
    o_r,
    d_r,
    infinity_r,
    *,
    sigma,
    omega,
    pair,
    matmul,
    need_h: bool = False,
    phase_weights=None,
    matrix_sharding=None,
    q_norm2=None,
):
    """Assemble strictly real ``float64`` tangential pencil ``(G_R, H_R_or_meta, O_R)`` at TRIM ``q = -q``.

    Composes multiplicatively with zero-``H``-materialization (``need_h=False``): all
    finite/infinity GEMMs, Sylvester solves, and outputs run purely in ``float64``, cutting
    tangential-fit HBM by 50% and GEMM FLOPs by 4x relative to ``complex128``.
    """
    p = tile_count(matrix_sharding)
    n_fin = int(q_r.shape[-1])
    if n_fin % (2 * p) != 0:
        raise ValueError(
            f"GATE tangential_real_pair: got: finite width {n_fin}; want: multiple of 2*p={2 * p}; "
            "why: every (Re, Im) micro-pair must stay rank-local"
        )
    qi, m1qi, m3qi = (
        _matrix_layout(jnp.real(a).astype(jnp.float64), matrix_sharding)
        for a in infinity_r
    )
    q_r = _matrix_layout(jnp.real(q_r).astype(jnp.float64), matrix_sharding)
    o_r = _matrix_layout(jnp.real(o_r).astype(jnp.float64), matrix_sharding)
    d_r = _matrix_layout(jnp.real(d_r).astype(jnp.float64), matrix_sharding)
    sigma = jnp.asarray(sigma, dtype=jnp.float64)
    omega = jnp.asarray(omega, dtype=jnp.float64)
    pair = jnp.asarray(pair, dtype=jnp.bool_)

    a = _matrix_layout(matmul(o_r, q_r, transa="C"), matrix_sharding)
    b = _matrix_layout(tile_adjoint(a, matrix_sharding), matrix_sharding)
    derivative = _matrix_layout(matmul(q_r, d_r, transa="C"), matrix_sharding)

    if matrix_sharding is None:
        g_ff = _finite_column_g_real_paired_tile(
            a, b, derivative, sigma, omega, pair, sigma, omega, pair,
        )
    else:
        g_ff = _matrix_layout(
            on_tiles(
                _finite_column_g_real_paired_tile,
                matrix_sharding,
                (a, b, derivative),
                rows=(sigma, omega, pair),
                cols=(sigma, omega, pair),
            ),
            matrix_sharding,
        )
    del derivative

    mesh = None if matrix_sharding is None else matrix_sharding.mesh
    if not need_h:
        if phase_weights is not None:
            g_ff_sym = _matrix_layout(hermitian_part(g_ff, mesh=mesh), matrix_sharding)
            a_sym = _matrix_layout(0.5 * (a + b), matrix_sharding)
            h_or_phase = _run_phase_charge(
                "finite_real", g_ff_sym, a_sym,
                sigma, omega, pair, sigma, omega, pair, phase_weights,
                matrix_sharding=matrix_sharding,
            )
            del g_ff_sym, a_sym
        else:
            h_or_phase = None
    else:
        h_or_phase = _matrix_layout(
            apply_real_shift_right(g_ff, sigma, omega, pair, matrix_sharding=matrix_sharding) - a,
            matrix_sharding,
        )
    del a, b
    return _finalize_even_pencil(
        g_ff, h_or_phase, (sigma, q_r, o_r), (qi, m1qi, m3qi),
        matmul=matmul, need_h=bool(need_h), phase_weights=phase_weights,
        matrix_sharding=matrix_sharding, real_shift=(sigma, omega, pair),
        h_meta_extra=dict(_real_paired=True, sigma=sigma, omega=omega, pair=pair),
        q_norm2=q_norm2,
    )


# ---- the even Gram matrix on the face, written into the derivative product's own tile ----
#
# With the infinity states as further columns, Q^ = [Q | Q_inf] and O^ = [O | 2 M1 Q_inf], one product
# A = O^^H Q^ holds every inner product of (W 18, W 19) but the confluent ones: G_f,inf = O^H Q_inf and
# G_inf,inf are entries of A, G_ff is its divided difference A - A^H, and H follows from G and A. Both
# products are R x R, so holding them beside G, its symmetrized copies and the division's temporaries
# took eleven R x R tiles. The derivative product is read only where two supports are confluent, entry
# by entry, so G overwrites it, a row strip at a time. The pencil axis is tile-interleaved (above):
# every rank's tile is [finite | infinity], and joining the blocks moves no byte.

#: Row strips of the assembly: the division computes four cases per entry, a few tiles' worth of
#: temporaries for a whole tile and a fraction of one for a sixteenth of it.
GRAM_STRIPS = 16


def _complex_gram_strip(a, b, d, row, col, w, finite):
    """Rows of G, and their share of the phase charge sums, for complex nodes ``s`` (Ry^2).

    ``a``, ``b`` [b,h,C] are rows of A and of A^H, ``d`` [b,h,F] of Q^H dW/ds Q, ``row``/``col`` the
    nodes of the rows and of the finite columns, ``w`` [b,h] the phase weights or None.
    """
    (sr,), (sc,) = row, col
    a_f, b_f = a[..., :finite], b[..., :finite]
    g_f = _finite_column_g(a_f, b_f, d, sr, sc)
    g = jnp.concatenate((g_f, a[..., finite:]), axis=-1)
    if w is None:
        return g, ()
    left = jnp.conj(sr)[:, :, None]
    h = jnp.concatenate((0.5 * ((sc[:, None, :] + left) * g_f - a_f - b_f),
                         left * a[..., finite:] - b[..., finite:]), axis=-1)
    w = w[:, :, None]
    return g, (jnp.sum(w * (g.imag * h.real), axis=-2), jnp.sum(w * (g.real * h.imag), axis=-2))


def _real_gram_strip(a, b, d, row, col, w, finite):
    """:func:`_complex_gram_strip` for real-paired states: ``row``/``col`` are (sigma, omega, pair)."""
    g_f = _finite_column_g_real_paired_tile(a[..., :finite], b[..., :finite], d, *row, *col)
    g = jnp.concatenate((g_f, a[..., finite:]), axis=-1)
    if w is None:
        return g, ()
    sigma, omega, pair = row
    left = _apply_real_shift_left_tile(g, sigma, -omega, pair)
    right = _apply_real_shift_right_tile(g_f, *col)
    h = jnp.concatenate((0.5 * (right + left[..., :finite] - a[..., :finite] - b[..., :finite]),
                         left[..., finite:] - b[..., finite:]), axis=-1)
    halves = lambda x: x.reshape(x.shape[0], x.shape[1] // 2, 2, x.shape[2])
    g2, h2, w = halves(g), halves(h), w[:, ::2, None]
    return g, (jnp.sum(w * g2[:, :, 0] * h2[:, :, 1], axis=-2), jnp.sum(w * g2[:, :, 1] * h2[:, :, 0], axis=-2))


@lru_cache(maxsize=16)
def gram_tiles_program(mesh, finite: int, real_paired: bool, phases: bool, strips: int = GRAM_STRIPS):
    """``(A, D, w, rows, cols) -> (G, phase sums)`` on the face; ``D`` is donated and becomes ``G``.

    ``A = O^^H Q^`` and ``D = Q^^H [dW/ds Q | 0]`` are [b,R,R] in the tile-interleaved order of
    [finite | infinity], ``w`` the [b,F] phase weights (``phases``; else ()), ``rows`` and ``cols`` the
    [b,F] node vectors of :func:`_complex_gram_strip` or :func:`_real_gram_strip`, all replicated.
    ``G`` is Hermitian up to the rounding of ``D`` in the confluent blocks. The phase sums are the two
    replicated [b,R] row sums of ``density_gram``, in the order of the tiles.
    """
    from jax import shard_map
    from jax.sharding import NamedSharding, PartitionSpec as P
    from distrib_la import cuda_lhs_jit
    from lxkit import ordered_psum
    p = int(mesh.shape["x"])
    if int(mesh.shape["y"]) != p or int(finite) % p:
        raise ValueError(f"GATE tangential_tile_order: got: {int(finite)} finite columns on a "
                         f"{p}x{int(mesh.shape['y'])} mesh; want: a multiple of a square mesh's side")
    f = int(finite) // p
    even = 2 if real_paired else 1                 # a (Re, Im) pair stays in one strip
    if f % even:
        raise ValueError(f"GATE tangential_real_pair: got: {f} finite rows per rank; want: an even number; "
                         "why: every (Re, Im) micro-pair must stay rank-local")
    strip_rows = _real_gram_strip if real_paired else _complex_gram_strip
    across = tuple((x * p + y, y * p + x) for x in range(p) for y in range(p))
    height = even * max(1, -(-f // (even * int(strips))))

    def adjoint_rows(a, lo, n):
        """Rows ``lo : lo + n`` of A^H: the same columns of the tile across the diagonal.

        They travel as one flat vector. XLA gives a slice the layout its transpose wants, and A the
        slice's: without the reshape in between, the loop held a transposed copy of the whole of A.
        """
        t = jax.lax.dynamic_slice_in_dim(a, lo, n, axis=-1)
        flat = t.reshape(t.shape[0], -1)
        return _adjoint((jax.lax.ppermute(flat, ("x", "y"), perm=across) if p > 1 else flat).reshape(t.shape))

    def local(a, g, w, rows, cols):
        def step(lo, n, carry):
            g, sums = carry
            cut = lambda v, axis: jax.lax.dynamic_slice_in_dim(v, lo, n, axis=axis)
            g_s, add = strip_rows(cut(a, -2), adjoint_rows(a, lo, n), cut(g, -2)[..., :f],
                                  tuple(cut(v, -1) for v in rows), cols, cut(w[0], -1) if phases else None, f)
            return (jax.lax.dynamic_update_slice_in_dim(g, g_s, lo, axis=-2),
                    tuple(s + t for s, t in zip(sums, add)))
        whole = f // height
        zero = jnp.zeros((a.shape[0], a.shape[-1]), jnp.float64)
        carry = jax.lax.fori_loop(0, whole, lambda i, c: step(i * height, height, c),
                                  (g, (zero, zero) if phases else ()))
        if f > whole * height:
            carry = step(whole * height, f - whole * height, carry)
        g, sums = carry
        n_inf = a.shape[-1] - f
        if n_inf:
            b = adjoint_rows(a, f, n_inf)
            corner = 0.5 * (a[..., f:, f:] + b[..., f:])
            g = jax.lax.dynamic_update_slice_in_dim(g, jnp.concatenate((b[..., :f], corner), -1), f, axis=-2)
        return g, tuple(jax.lax.all_gather(ordered_psum(s, "x").T, "y", axis=0, tiled=True).T for s in sums)

    face, rep, row, col = P(None, "x", "y"), P(), P(None, "x"), P(None, "y")
    n_nodes = 3 if real_paired else 1
    out = (face, (rep, rep) if phases else ())
    sharded = lambda spec: NamedSharding(mesh, spec)
    return cuda_lhs_jit(
        mesh, shard_map(local, mesh=mesh, check_vma=False, out_specs=out,
                        in_specs=(face, face, (row,) if phases else (), (row,) * n_nodes, (col,) * n_nodes)),
        donate_argnums=(1,), out_shardings=(sharded(face), (sharded(rep),) * 2 if phases else ()))


@lru_cache(maxsize=32)
def tile_panels_program(mesh, kind: str, width: int = 0):
    """Rank-local column work on face panels, no byte moved: ``join`` [b,n,F] and [b,n,r] in the
    tile-interleaved order, ``pad`` with ``width`` zero columns, ``tail`` the last ``width`` columns of
    the tiles and ``head`` the others, ``cols`` scales columns and ``both`` rows and columns (the operand
    donated)."""
    from jax import shard_map
    from jax.sharding import NamedSharding, PartitionSpec as P
    p = int(mesh.shape["y"])
    face = P(None, "x", "y")
    each = int(width) // p
    body, specs = {
        "join": (lambda a, b: jnp.concatenate((a, b), axis=-1), (face, face)),
        "pad": (lambda a: jnp.pad(a, ((0, 0), (0, 0), (0, each))), (face,)),
        "head": (lambda a: a[..., :a.shape[-1] - each], (face,)),
        "tail": (lambda a: a[..., a.shape[-1] - each:], (face,)),
        "cols": (lambda a, s: a * s[:, None, :], (face, P(None, "y"))),
        "both": (lambda a, r, s: a * r[:, :, None] * s[:, None, :], (face, P(None, "x"), P(None, "y"))),
    }[kind]
    return jax.jit(shard_map(body, mesh=mesh, in_specs=specs, out_specs=face, check_vma=False),
                   out_shardings=NamedSharding(mesh, face),
                   donate_argnums=(0,) if kind in ("cols", "both") else ())


def ordered_infinity_pencil_column(finite, infinity, *, matmul, matrix_sharding=None):
    """Infinity rows of the linear particle-hole pencil (z s3 - M).

    ``finite=(z,Q,O)`` carries complex z in Ry ([R] or [b,R]) and [b,n,R]
    face panels. ``infinity=(Q_inf, M0 Q_inf, M1 Q_inf, M2 Q_inf, M3 Q_inf)``
    with physical z-moments Wc(z) = sum_n 2 M_n z^-(n+1); M0 and M2 are odd
    under time reversal. States are k0 = s3 C^H Q and k1 = s3 M s3 C^H Q.
    Returns G/H infinity-finite rows [b,2r,R], the [b,2r,2r] infinity
    blocks and the outputs C k [b,n,2r], the k0 and k1 blocks joined in the
    tile-interleaved order of ``matrix_sharding``. No full moment matrix is retained.
    """
    z, q, output = finite
    qi, m0qi, m1qi, m2qi, m3qi = infinity
    z = jnp.broadcast_to(z, (q.shape[0], q.shape[-1]))[:, None, :]
    fi = matmul(qi, output, transa="C")
    q0 = 2 * matmul(m0qi, q, transa="C")
    q1 = 2 * matmul(m1qi, q, transa="C")
    ms = matrix_sharding
    g = tile_join((fi, fi * z - q0), -2, ms)
    h = tile_join((fi * z - q0, fi * z * z - q0 * z - q1), -2, ms)
    p0, p1, p2, p3 = (2 * matmul(qi, m, transa="C") for m in (m0qi, m1qi, m2qi, m3qi))
    gii = tile_block(((p0, p1), (p1, p2)), ms)
    hii = tile_block(((p1, p2), (p2, p3)), ms)
    return tuple(_matrix_layout(a, ms) for a in (g, h, gii, hii, 2 * tile_join((m0qi, m1qi), -1, ms)))


def _finite_block_gh(a, b, derivative, z_row, z_col):
    """(G, H) of one finite resolvent-identity block from precomputed products."""
    denominator = z_col[:, None, :] - jnp.conj(z_row[:, :, None])
    scale = jnp.maximum(1.0, jnp.maximum(jnp.abs(z_row[:, :, None]),
                                        jnp.abs(z_col[:, None, :])))
    confluent = jnp.abs(denominator) <= 8 * jnp.finfo(jnp.float64).eps * scale
    safe = jnp.where(confluent, 1.0 + 0j, denominator)
    g = jnp.where(confluent, -derivative, (a - b) / safe)
    return g, z_col[:, None, :] * g - a


def _eval_finite_block_gh(a, b, derivative, z_row, z_col, ms):
    """Evaluate ``_finite_block_gh`` on whole matrices or face tiles without replication."""
    if ms is None:
        face = face_sharding(a)
        out = None if face is None else (face, face)
        return on_face(_finite_block_gh, out, a, b, derivative, z_row, z_col)
    g, h = on_tiles(_finite_block_gh, ms, (a, b, derivative),
                    rows=(z_row,), cols=(z_col,), outputs=2)
    return _matrix_layout(g, ms), _matrix_layout(h, ms)


def _paired_finite_blocks_tile(m_pp, m_pm, m_mp, m_mm, row_inv, col_inv):
    """Direct (ww, wv, vv) paired-basis congruence on 4 (half x half) blocks."""
    ww = 0.25 * (m_pp + m_pm + m_mp + m_mm)
    wv = 0.5 * (m_pp - m_pm + m_mp - m_mm) * col_inv[:, None, :]
    vv = jnp.conj(row_inv)[:, :, None] * (m_pp - m_pm - m_mp + m_mm) * col_inv[:, None, :]
    return ww, wv, vv


def _inf_gh_rows_tile(fi_p, fi_m, q0_h, q1_h, z_p, z_m):
    """Infinity-finite rows of (G, H) for the (+) and (-) finite halves."""
    zp = z_p[:, None, :]
    zm = z_m[:, None, :]
    gk1_p = fi_p * zp - q0_h
    gk1_m = fi_m * zm - q0_h
    hk1_p = gk1_p * zp - q1_h
    hk1_m = gk1_m * zm - q1_h
    return fi_p, fi_m, gk1_p, gk1_m, gk1_p, gk1_m, hk1_p, hk1_m


def _paired_inf_rows_tile(k0_p, k0_m, k1_p, k1_m, col_inv):
    """Paired-column infinity-finite rows (w_inf/v_inf vs w_f/v_f)."""
    return (
        0.5 * (k1_p + k1_m),
        (k1_p - k1_m) * col_inv[:, None, :],
        0.5 * (k0_p + k0_m),
        (k0_p - k0_m) * col_inv[:, None, :],
    )


def _paired_output_halves_tile(o_p, o_m, col_inv):
    """Finite paired output columns (O_w, O_v) from (O_+, O_-)."""
    return 0.5 * (o_p + o_m), (o_p - o_m) * col_inv[:, None, :]


def _concat_ordered_states(states, matrix_sharding):
    """Join ``states`` tuples into ``(z, q, output, derivative)`` pinned to ``matrix_sharding``."""
    if len(states) == 1:
        z_raw, q, output, derivative = states[0]
        z = jnp.broadcast_to(jnp.asarray(z_raw, jnp.complex128), (q.shape[0], q.shape[-1]))
    else:
        q = jnp.concatenate([state[1] for state in states], axis=-1)
        output = jnp.concatenate([state[2] for state in states], axis=-1)
        derivative = jnp.concatenate([state[3] for state in states], axis=-1)
        z = jnp.concatenate([jnp.broadcast_to(jnp.asarray(state[0], jnp.complex128),
                             (state[1].shape[0], state[1].shape[-1]))
                             for state in states], axis=-1)
    q, output, derivative = (_matrix_layout(a, matrix_sharding) for a in (q, output, derivative))
    return z, q, output, derivative


def _ordered_finite_half_blocks(
    z, q, output, derivative, *, matmul, matrix_sharding, paired_q: bool = True,
):
    """Compute symmetrized (half x half) finite blocks of G and H.

    When ``paired_q=True``, exploits paired direction equality ``Q_mirror == Q_orig``
    (verified into the returned ``q_paired`` boolean) to cut Stage-1 finite GEMMs in
    half (4 ``half x half`` products instead of 2 ``(2*half)^2``) and avoid
    materializing ``(2*half)^2`` intermediates.
    """
    ms = matrix_sharding
    p = tile_count(ms)
    half = int(q.shape[-1]) // 2
    q_p, q_m = tile_split(q, (half, half), -1, ms)
    q_paired = jnp.all(q_m == q_p)
    o_p, o_m = tile_split(output, (half, half), -1, ms)
    d_p, d_m = tile_split(derivative, (half, half), -1, ms)
    z_p, z_m = split_vectors(z, (half, half), p)
    if paired_q:
        a_p = matmul(o_p, q_p, transa="C")
        a_m = matmul(o_m, q_p, transa="C")
        ah_p = tile_adjoint(a_p, ms)
        ah_m = tile_adjoint(a_m, ms)
        b_p = matmul(q_p, d_p, transa="C")
        b_m = matmul(q_p, d_m, transa="C")
        g_pp, h_pp = _eval_finite_block_gh(a_p, ah_p, b_p, z_p, z_p, ms)
        g_pm, h_pm = _eval_finite_block_gh(a_p, ah_m, b_m, z_p, z_m, ms)
        g_mp, h_mp = _eval_finite_block_gh(a_m, ah_p, b_p, z_m, z_p, ms)
        g_mm, h_mm = _eval_finite_block_gh(a_m, ah_m, b_m, z_m, z_m, ms)
        del a_p, a_m, ah_p, ah_m, b_p, b_m
    else:
        a_pp = matmul(o_p, q_p, transa="C")
        a_pm = matmul(o_p, q_m, transa="C")
        a_mp = matmul(o_m, q_p, transa="C")
        a_mm = matmul(o_m, q_m, transa="C")
        b_pp = matmul(q_p, d_p, transa="C")
        b_pm = matmul(q_p, d_m, transa="C")
        b_mp = matmul(q_m, d_p, transa="C")
        b_mm = matmul(q_m, d_m, transa="C")
        g_pp, h_pp = _eval_finite_block_gh(a_pp, tile_adjoint(a_pp, ms), b_pp, z_p, z_p, ms)
        g_pm, h_pm = _eval_finite_block_gh(a_pm, tile_adjoint(a_mp, ms), b_pm, z_p, z_m, ms)
        g_mp, h_mp = _eval_finite_block_gh(a_mp, tile_adjoint(a_pm, ms), b_mp, z_m, z_p, ms)
        g_mm, h_mm = _eval_finite_block_gh(a_mm, tile_adjoint(a_mm, ms), b_mm, z_m, z_m, ms)
        del a_pp, a_pm, a_mp, a_mm, b_pp, b_pm, b_mp, b_mm
    del q_m
    g_pp = tile_hermitian(g_pp, ms)
    g_mm = tile_hermitian(g_mm, ms)
    g_pm = 0.5 * (g_pm + tile_adjoint(g_mp, ms))
    g_mp = tile_adjoint(g_pm, ms)
    h_pp = tile_hermitian(h_pp, ms)
    h_mm = tile_hermitian(h_mm, ms)
    h_pm = 0.5 * (h_pm + tile_adjoint(h_mp, ms))
    h_mp = tile_adjoint(h_pm, ms)
    return (g_pp, g_pm, g_mp, g_mm), (h_pp, h_pm, h_mp, h_mm), (q_p, o_p, o_m, z_p, z_m, q_paired)


def assemble_ordered_paired_pencil(
    states, infinity, active_columns, *, matmul, matrix_sharding=None, paired_q: bool = True,
):
    """Assemble the ordered pencil directly into ``(hvv x hvv)`` paired blocks ``(ww, wv, vv)``.

    Avoids materializing the full ``(2*hvv)^2`` ``(G, H)`` matrices (2x fewer Stage-1 GEMMs
    and ~4x lower Stage-1 peak VRAM on large ordered pencils while remaining mathematically
    identical to ``paired_members(assemble_ordered_tangential_pencil(...), ...)`` to < 1e-13).
    """
    ms = matrix_sharding
    p = tile_count(ms)
    z, q, output, derivative = _concat_ordered_states(states, ms)
    finite = int(z.shape[-1])
    side = int(active_columns.shape[-1])
    if finite % 2 or (side - finite) % 2:
        raise ValueError(
            f"GATE tangential_orientation_pair: got: {finite} finite and {side - finite} infinity "
            "columns; want: even counts; why: the ordered cut acts in the paired basis"
        )
    half, n_inf = finite // 2, (side - finite) // 2
    nodes, mirror = split_vectors(z, (half, half), p)
    live_f, live_mirror, live_inf, live_inf1 = split_vectors(
        active_columns, (half, half, n_inf, n_inf), p)
    paired = jnp.all(mirror == -nodes) & jnp.all(live_mirror == live_f) & jnp.all(live_inf1 == live_inf)
    inverse = jnp.where(live_f, 1 / jnp.where(live_f, 2 * nodes, 1), 0)

    g_halves, h_halves, (q_p, o_p, o_m, z_p, z_m, q_paired) = _ordered_finite_half_blocks(
        z, q, output, derivative, matmul=matmul, matrix_sharding=ms, paired_q=bool(paired_q))
    paired = paired & q_paired
    del q, output, derivative

    def _pair_fin(halves):
        if ms is None:
            face = face_sharding(halves[0])
            out = None if face is None else (face,) * 3
            return on_face(_paired_finite_blocks_tile, out, *halves, inverse, inverse)
        return on_tiles(_paired_finite_blocks_tile, ms, halves,
                        rows=(inverse,), cols=(inverse,), outputs=3)

    g_ww, g_wv, g_vv = _pair_fin(g_halves)
    del g_halves
    h_ww, h_wv, h_vv = _pair_fin(h_halves)
    del h_halves

    if ms is None:
        face = face_sharding(o_p)
        out2 = None if face is None else (face, face)
        o_w, o_v = on_face(_paired_output_halves_tile, out2, o_p, o_m, inverse)
    else:
        o_w, o_v = on_tiles(_paired_output_halves_tile, ms, (o_p, o_m), cols=(inverse,), outputs=2)

    if infinity is not None:
        qi, m0qi, m1qi, m2qi, m3qi = infinity
        fi_p = matmul(qi, o_p, transa="C")
        fi_m = matmul(qi, o_m, transa="C")
        q0_h = 2 * matmul(m0qi, q_p, transa="C")
        q1_h = 2 * matmul(m1qi, q_p, transa="C")
        if ms is None:
            gk0_p, gk0_m, gk1_p, gk1_m, hk0_p, hk0_m, hk1_p, hk1_m = _inf_gh_rows_tile(
                fi_p, fi_m, q0_h, q1_h, z_p, z_m)
            g_winf_wf, g_winf_vf, g_vinf_wf, g_vinf_vf = _paired_inf_rows_tile(
                gk0_p, gk0_m, gk1_p, gk1_m, inverse)
            h_winf_wf, h_winf_vf, h_vinf_wf, h_vinf_vf = _paired_inf_rows_tile(
                hk0_p, hk0_m, hk1_p, hk1_m, inverse)
        else:
            gk0_p, gk0_m, gk1_p, gk1_m, hk0_p, hk0_m, hk1_p, hk1_m = on_tiles(
                _inf_gh_rows_tile, ms, (fi_p, fi_m, q0_h, q1_h), cols=(z_p, z_m), outputs=8)
            g_winf_wf, g_winf_vf, g_vinf_wf, g_vinf_vf = on_tiles(
                _paired_inf_rows_tile, ms, (gk0_p, gk0_m, gk1_p, gk1_m), cols=(inverse,), outputs=4)
            h_winf_wf, h_winf_vf, h_vinf_wf, h_vinf_vf = on_tiles(
                _paired_inf_rows_tile, ms, (hk0_p, hk0_m, hk1_p, hk1_m), cols=(inverse,), outputs=4)
        del fi_p, fi_m, q0_h, q1_h, gk0_p, gk0_m, gk1_p, gk1_m, hk0_p, hk0_m, hk1_p, hk1_m
        p0_h, p1_h, p2_h, p3_h = (
            tile_hermitian(2 * matmul(qi, m, transa="C"), ms)
            for m in (m0qi, m1qi, m2qi, m3qi)
        )
        g_ww = tile_block(((g_ww, tile_adjoint(g_winf_wf, ms)), (g_winf_wf, p2_h)), ms)
        g_wv = tile_block(((g_wv, tile_adjoint(g_vinf_wf, ms)), (g_winf_vf, p1_h)), ms)
        g_vv = tile_block(((g_vv, tile_adjoint(g_vinf_vf, ms)), (g_vinf_vf, p0_h)), ms)
        del g_winf_wf, g_winf_vf, g_vinf_wf, g_vinf_vf, p0_h
        h_ww = tile_block(((h_ww, tile_adjoint(h_winf_wf, ms)), (h_winf_wf, p3_h)), ms)
        h_wv = tile_block(((h_wv, tile_adjoint(h_vinf_wf, ms)), (h_winf_vf, p2_h)), ms)
        h_vv = tile_block(((h_vv, tile_adjoint(h_vinf_vf, ms)), (h_vinf_vf, p1_h)), ms)
        del h_winf_wf, h_winf_vf, h_vinf_wf, h_vinf_vf, p1_h, p2_h, p3_h
        o_w = tile_join((o_w, 2 * m1qi), -1, ms)
        o_v = tile_join((o_v, 2 * m0qi), -1, ms)
    del q_p, o_p, o_m

    g_ww, g_wv, g_vv, h_ww, h_wv, h_vv, o_w, o_v = (
        _matrix_layout(a, ms) for a in (g_ww, g_wv, g_vv, h_ww, h_wv, h_vv, o_w, o_v))
    return dict(
        _paired_pencil=True,
        g_ww=g_ww, g_wv=g_wv, g_vv=g_vv,
        h_ww=h_ww, h_wv=h_wv, h_vv=h_vv,
        o_w=o_w, o_v=o_v,
        points=z, nodes=nodes, inverse=inverse,
        live_f=live_f, live_inf=live_inf, paired=paired,
        side=side, half=half,
    )


def assemble_ordered_tangential_pencil(
    states, infinity, *, matmul, matrix_sharding=None, paired_q: bool = False,
):
    """Assemble G=X^H s3 X, H=X^H M X and O=C X for time-reversal-broken data.

    ``states`` holds ``(z,Q,WQ,dW/dz Q)`` with complex z in Ry, not s=z**2,
    in the paired layout of ``select_round_states(ordered=True)``: every state
    X(z) followed, after all originals, by its mirror X(-z) on the same
    directions. The resolvent-identity column of ``finite_pencil_column`` is
    exact for the linear pencil (z s3 - M) as written. ``infinity`` is None for
    a finite-state bank, else the five panels of
    ``ordered_infinity_pencil_column``. Returns Hermitian G, H, O and the
    finite nodes z [b,R_finite] that the paired reduction needs, in the
    tile-interleaved order of ``matrix_sharding`` (whole matrices: finite columns,
    then k0, then k1). Pass ``paired_q=True`` only when mirror halves are
    guaranteed to share identical directions ``Q_mirror == Q_orig``.
    """
    ms = matrix_sharding
    z, q, output, derivative = _concat_ordered_states(states, ms)
    if paired_q and int(q.shape[-1]) % 2 == 0:
        (g_pp, g_pm, g_mp, g_mm), (h_pp, h_pm, h_mp, h_mm), _ = _ordered_finite_half_blocks(
            z, q, output, derivative, matmul=matmul, matrix_sharding=ms, paired_q=True)
        del derivative
        g = tile_block(((g_pp, g_pm), (g_mp, g_mm)), ms)
        h = tile_block(((h_pp, h_pm), (h_mp, h_mm)), ms)
        del g_pp, g_pm, g_mp, g_mm, h_pp, h_pm, h_mp, h_mm
        finite = (z, q, output)
    else:
        finite = (z, q, output)
        g, h = finite_pencil_column(finite, (z, q, output, derivative), matmul=matmul, matrix_sharding=ms)
        del derivative
    # The finite and infinity blocks join on every rank's own tiles (the infinity rows'
    # adjoint is one exchange across the grid's diagonal), so no rank holds more than its tile.
    if infinity is not None:
        gi, hi, gii, hii, oi = ordered_infinity_pencil_column(finite, infinity, matmul=matmul, matrix_sharding=ms)
        g = tile_block(((g, tile_adjoint(gi, ms)), (gi, gii)), ms)
        h = tile_block(((h, tile_adjoint(hi, ms)), (hi, hii)), ms)
        del gi, hi, gii, hii
        output = tile_join((output, oi), -1, ms)
    return (*(_matrix_layout(a, ms) for a in (tile_hermitian(g, ms), tile_hermitian(h, ms), output)), z)
