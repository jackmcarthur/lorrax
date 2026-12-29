"""Resolvent-identity pencil columns for the tangential construction.

The even pencil in s = z**2 (W 18, W 19) and the ordered particle-hole pencil
(z sigma_3 - M) (W 25, W 26) of docs/theory/tangential-w-model.md. Every
[b, R, R] block is assembled on the x/y face through distrib_la.blocks; eager
concatenation and a + a^H of face-sharded operands come out replicated.
"""

from __future__ import annotations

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


def _finite_phase_charge_terms(g_sym, a_sym, sa, sb, weights, *, matrix_sharding=None):
    """Contract ``sum_i w_i (Im(G_ij) Re(H_ij), Re(G_ij) Im(H_ij))`` without materializing ``H_ff``.

    Uses the exact identity ``H_ff_sym = 0.5 * (s_col + conj(s_row)) * G_ff_sym - A_sym``
    (valid for both non-confluent and confluent blocks, since ``s_col = conj(s_row)`` on
    confluent entries), keeping ``H_ff`` purely register-resident inside the row reduction.
    """
    from lxkit import ordered_psum
    if matrix_sharding is not None:
        from jax import shard_map
        from jax.sharding import PartitionSpec as P
        face, row, col, rep = P(None, "x", "y"), P(None, "x"), P(None, "y"), P()

        def _local(g_t, a_t, sa_r, sb_c, w_r):
            s_avg = 0.5 * (sb_c[:, None, :] + jnp.conj(sa_r[:, :, None]))
            h_t = s_avg * g_t - a_t
            im_re_loc = jnp.sum(w_r[:, :, None] * (g_t.imag * h_t.real), axis=-2)
            re_im_loc = jnp.sum(w_r[:, :, None] * (g_t.real * h_t.imag), axis=-2)
            im_re_y = ordered_psum(im_re_loc, "x")
            re_im_y = ordered_psum(re_im_loc, "x")
            return (
                jax.lax.all_gather(im_re_y, "y", axis=-1, tiled=True),
                jax.lax.all_gather(re_im_y, "y", axis=-1, tiled=True),
            )

        return shard_map(
            _local,
            mesh=matrix_sharding.mesh,
            in_specs=(face, face, row, col, row),
            out_specs=(rep, rep),
            check_vma=False,
        )(g_sym, a_sym, sa, sb, weights)

    s_avg = 0.5 * (sb[:, None, :] + jnp.conj(sa[:, :, None]))
    h_val = s_avg * g_sym - a_sym
    im_re = jnp.sum(weights[:, :, None] * (g_sym.imag * h_val.real), axis=-2)
    re_im = jnp.sum(weights[:, :, None] * (g_sym.real * h_val.imag), axis=-2)
    return im_re, re_im


def _infinity_phase_charge_terms(gi, hi, weights, *, matrix_sharding=None):
    """Contract finite rows ``i`` against infinity columns ``F + k`` via ``G_{i,F+k}=conj(gi_{k,i})``."""
    from lxkit import ordered_psum
    if matrix_sharding is not None:
        from jax import shard_map
        from jax.sharding import PartitionSpec as P
        face, col, rep = P(None, "x", "y"), P(None, "y"), P()

        def _local(gi_t, hi_t, w_c):
            # G_{i,F+k} = conj(gi_{k,i}), H_{i,F+k} = conj(hi_{k,i}) ->
            # G.imag * H.real = -gi.imag * hi.real, G.real * H.imag = -gi.real * hi.imag.
            im_re_loc = -jnp.sum(w_c[:, None, :] * (gi_t.imag * hi_t.real), axis=-1)
            re_im_loc = -jnp.sum(w_c[:, None, :] * (gi_t.real * hi_t.imag), axis=-1)
            im_re_x = ordered_psum(im_re_loc, "y")
            re_im_x = ordered_psum(re_im_loc, "y")
            return (
                jax.lax.all_gather(im_re_x, "x", axis=-1, tiled=True),
                jax.lax.all_gather(re_im_x, "x", axis=-1, tiled=True),
            )

        return shard_map(
            _local,
            mesh=matrix_sharding.mesh,
            in_specs=(face, face, col),
            out_specs=(rep, rep),
            check_vma=False,
        )(gi, hi, weights)

    im_re = -jnp.sum(weights[:, None, :] * (gi.imag * hi.real), axis=-1)
    re_im = -jnp.sum(weights[:, None, :] * (gi.real * hi.imag), axis=-1)
    return im_re, re_im


def pencil_h_diagonal(g_diag, s, q_f, o_f, qi=None, m3qi=None, *, matrix_sharding=None):
    """Compute ``diag(H)`` in ``O(n R)`` without materializing the ``R x R`` matrix ``H``.

    Finite columns use ``Re(s_j * diag(G)_j - O_f[:, j]^H Q_f[:, j])``; infinity columns
    (when ``qi`` and ``m3qi`` are provided) use ``Re(2 * Q_inf[:, k]^H (M_3 Q_inf)[:, k])``.
    """
    from lxkit import ordered_psum
    n_fin = int(q_f.shape[-1])
    s_b = jnp.broadcast_to(s, (q_f.shape[0], n_fin))

    def _col_inner(left, right):
        if matrix_sharding is not None:
            from jax import shard_map
            from jax.sharding import PartitionSpec as P
            face, rep = P(None, "x", "y"), P()

            def _loc(l_t, r_t):
                loc = jnp.sum(jnp.conj(l_t) * r_t, axis=-2)
                red = ordered_psum(loc, "x")
                return jax.lax.all_gather(red, "y", axis=-1, tiled=True)

            return shard_map(
                _loc, mesh=matrix_sharding.mesh, in_specs=(face, face), out_specs=rep, check_vma=False,
            )(left, right)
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
        phase_f = _finite_phase_charge_terms(
            g_sym, a_sym, sa, sb, phase_weights, matrix_sharding=matrix_sharding,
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
                           phase_weights=None, matrix_sharding=None):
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
    if not need_h:
        if phase_weights is None:
            return gi, None, gii, None, oi
        s = jnp.broadcast_to(s, (q.shape[0], q.shape[-1]))
        hi = gi * s[:, None, :] - 2 * matmul(m1qi, q, transa="C")
        phase_i = _infinity_phase_charge_terms(
            gi, hi, phase_weights, matrix_sharding=matrix_sharding,
        )
        return gi, phase_i, gii, None, oi
    s = jnp.broadcast_to(s, (q.shape[0], q.shape[-1]))
    hi = gi * s[:, None, :] - 2 * matmul(m1qi, q, transa="C")
    hii = 2 * matmul(qi, m3qi, transa="C")
    return gi, hi, gii, hii, oi


def assemble_tangential_pencil(states, infinity, *, matmul, need_h: bool = True,
                               phase_weights=None, matrix_sharding=None):
    """Assemble G, H and O from bounded-sample action panels.

    ``states`` is an ordered sequence of ``(s,Q,WQ,dWQ)`` tuples, where
    s is scalar or [b,r_a] Ry**2; panels are complex128 [b,n,r_a] face tiles.
    Each state preserves its own role, even when samples are shared.
    ``infinity`` contains Q_inf, M1 Q_inf, M3 Q_inf [b,n,r_inf].
    Only narrow panels and the dense pencil are resident here; full W
    samples must already have been released by their bounded producer.

    When ``need_h=False``, skips materializing the ``R x R`` matrix ``H`` and
    returns ``(G, h_meta, O)`` where ``h_meta`` carries only the narrow panels
    ``(q_f, points, qi, m3qi)`` (and ``phase_terms`` if ``phase_weights`` is
    supplied for ``density_gram=True``) needed to project ``H_Z = Z_s^H H Z_s``
    directly inside :func:`gw.tangential_reduction.even_keep_stage`.
    """
    if len(states) == 1:
        s_raw, q, output, derivative = states[0]
        s = jnp.broadcast_to(jnp.asarray(s_raw, jnp.complex128), (q.shape[0], q.shape[-1]))
    else:
        q = jnp.concatenate([state[1] for state in states], axis=-1)
        output = jnp.concatenate([state[2] for state in states], axis=-1)
        derivative = jnp.concatenate([state[3] for state in states], axis=-1)
        s = jnp.concatenate([jnp.broadcast_to(jnp.asarray(state[0], jnp.complex128),
                             (state[1].shape[0], state[1].shape[-1]))
                             for state in states], axis=-1)
    finite = (s, q, output)
    # All finite columns share three products. The confluent derivative and
    # support coordinates remain column-specific, including repeated roles.
    g, h = finite_pencil_column(
        finite, (s, q, output, derivative), matmul=matmul,
        matrix_sharding=matrix_sharding, need_h=bool(need_h),
        phase_weights=phase_weights,
    )
    gi, hi, gii, hii, oi = infinity_pencil_column(
        finite, infinity, matmul=matmul, need_h=bool(need_h),
        phase_weights=phase_weights, matrix_sharding=matrix_sharding,
    )
    mesh = None if matrix_sharding is None else matrix_sharding.mesh
    if not need_h:
        g_full = _matrix_layout(hermitian_block(g, gi, gii), matrix_sharding)
        g_full = _matrix_layout(hermitian_part(g_full, mesh=mesh), matrix_sharding)
        o_full = _matrix_layout(join_columns(output, oi), matrix_sharding)
        qi, _, m3qi = infinity
        h_meta = dict(
            _implicit_h=True,
            q_f=_matrix_layout(q, matrix_sharding),
            points=s,
            qi=_matrix_layout(qi, matrix_sharding),
            m3qi=_matrix_layout(m3qi, matrix_sharding),
        )
        if phase_weights is not None:
            h_meta["phase_terms"] = (
                jnp.concatenate((h[0], hi[0]), axis=-1),
                jnp.concatenate((h[1], hi[1]), axis=-1),
            )
        return g_full, h_meta, o_full
    # Face blocks: eager concatenation with the adjoint (y/x) infinity rows and eager
    # a + a^H would return a replicated [b,side,side] G and H on every rank.
    g, h = hermitian_block(g, gi, gii), hermitian_block(h, hi, hii)
    return hermitian_part(g, mesh=mesh), hermitian_part(h, mesh=mesh), join_columns(output, oi)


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
