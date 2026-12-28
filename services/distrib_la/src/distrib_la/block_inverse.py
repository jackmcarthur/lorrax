"""Blocked 2D Cholesky, triangular solve, HPD check, and matrix inverse on ``P(None, 'x', 'y')``.

For positive definite face stacks above :data:`_GATHER_EXTENT` on a ``p x p`` square mesh
(``p >= 2``), :func:`block_cholesky_factor`, :func:`block_tri_solve`, :func:`block_cho_solve`,
:func:`block_hpd_check`, :func:`block_cholesky`, and :func:`block_inverse` (``hermitian=True``)
run a right-looking block-cyclic Cholesky factorization and forward/backward triangular solves
directly on the 2D face layout with strict ``O(1)`` per-rank panel memory (``<= 64 MiB`` per
panel, ``<= 128 MiB`` per panel pair) and ``O(J)`` collectives.

The cyclic block order interleaves local blocks ``(j, rx) -> j * p + rx`` in-place with zero
data redistribution, keeping all ``p^2`` ranks load-balanced across every trailing GEMM while
preserving ``L L^H = A`` and ``L^-1 L = I`` to ``O(eps * sqrt(cond(A)))``.  Non-positive-definite
inputs cleanly produce ``NaN`` (never raising FFI errors).

Non-Hermitian :func:`block_inverse` (``hermitian=False``) retains 2x2 block recursion for
matrices whose leading blocks are invertible without pivoting (positive definite Hermitian part
or ``|1 - A| < 1``).
"""
from __future__ import annotations

from functools import lru_cache, partial

import jax
import jax.numpy as jnp
from jax import lax, shard_map
from jax.sharding import NamedSharding, PartitionSpec as P

from lxkit import memory, ordered_psum, to_transpose_partner

from distrib_la._collectives import warm_mesh_cliques
from distrib_la._panel_matmul import panel_matmul
from distrib_la.blocks import hermitian_part
from distrib_la.local_lu import solve_local, tri_solve_local

__all__ = [
    "block_cholesky",
    "block_cholesky_factor",
    "block_cho_solve",
    "block_hpd_check",
    "block_inverse",
    "block_inverse_local",
    "block_tri_solve",
]

_FACE = P(None, "x", "y")
#: Up to this extent the matrix is gathered and solved on every rank.
_GATHER_EXTENT = 2048
#: Maximum gathered ``(b_chunk, n, n)`` workspace per rank inside :func:`_gathered_op_program`.
_GATHER_CHUNK_BYTES = 256 << 20
#: Columns per sweep on one device for non-Hermitian ``block_inverse_local``.
_SWEEP_EXTENT = 384
#: Maximum bytes per rank for one live Cholesky/TRSM panel (two live panels <= 128 MiB).
_CHOL_PANEL_BYTES = 64 << 20
#: Maximum macro-block diagonal extent ``p * w`` factored locally per Cholesky round.
_CHOL_MAX_BLOCK = 2048
#: Maximum shrinking stages in blocked 2D Cholesky/TRSM (bounds HLO size for arbitrary N).
_CHOL_MAX_STAGES = 6
#: Quantized SUMMA panel budget bounds, bytes per rank.
_PANEL_CAP_FLOOR = 64 << 20
_PANEL_CAP_CEIL = 1 << 30


def _dagger(a):
    return jnp.conj(jnp.swapaxes(a, -1, -2))


def _glue(x11, x12, x21, x22):
    return jnp.concatenate([jnp.concatenate([x11, x12], axis=2),
                            jnp.concatenate([x21, x22], axis=2)], axis=1)


def _gather_y_cols(x):
    """Gather axis-2 columns across ``'y'`` via leading-axis ``all_gather`` (Rule 5.2B)."""
    return jnp.moveaxis(lax.all_gather(jnp.moveaxis(x, 2, 0), "y", axis=0, tiled=True), 0, 2)


def _gather_x_rows(x):
    """Gather axis-1 rows across ``'x'`` via leading-axis ``all_gather`` (Rule 5.2B)."""
    return jnp.moveaxis(lax.all_gather(jnp.moveaxis(x, 1, 0), "x", axis=0, tiled=True), 0, 1)


def _stage_bounds(n_blocks: int, max_stages: int = _CHOL_MAX_STAGES) -> tuple[tuple[int, int], ...]:
    """Partition ``[0, n_blocks)`` into at most ``max_stages`` shrinking intervals."""
    if n_blocks <= max_stages:
        return tuple((j, j + 1) for j in range(n_blocks))
    pts = [0]
    for s in range(1, max_stages):
        pt = (s * n_blocks) // max_stages
        if pt > pts[-1]:
            pts.append(pt)
    if pts[-1] < n_blocks:
        pts.append(n_blocks)
    return tuple(zip(pts[:-1], pts[1:]))


def _chol_panel_width(m: int, p: int, itemsize: int) -> int:
    """Balanced local panel width ``w`` keeping ``p * w <= min(_CHOL_MAX_BLOCK, _GATHER_EXTENT)``
    and one panel ``m * (p * w) * itemsize <= _CHOL_PANEL_BYTES``."""
    b_cap = min(_CHOL_MAX_BLOCK, max(p, _GATHER_EXTENT))
    w_from_block = max(1, b_cap // p)
    w_from_mem = max(1, _CHOL_PANEL_BYTES // max(1, m * p * itemsize))
    w_max = max(1, min(w_from_block, w_from_mem, m))
    n_blk = max(1, -(-m // w_max))
    w = max(1, -(-m // n_blk))
    if w >= 16:
        w_al = -(-w // 8) * 8
        if (w_al <= w_max and -(-m // w_al) == n_blk
                and (n_blk * w_al) * (p * w_al) * itemsize <= _CHOL_PANEL_BYTES):
            w = w_al
    return w


def block_inverse_local(a, *, hermitian: bool = True):
    """Inverse of a stack ``(b, n, n)`` on one device; traceable (:func:`local_batch` kernels).

    For ``hermitian=True`` runs direct zero-padding Cholesky + triangular solve + Gram
    (``L = cholesky(Herm(a))``, ``X = L^-1``, ``X^H X``): 3 XLA ops, ROCm >2 GiB safe via
    :func:`tri_solve_local`, and cleanly returns ``NaN`` on non-HPD inputs.

    For ``hermitian=False`` runs unpivoted block Gauss-Jordan sweeps of width
    :data:`_SWEEP_EXTENT` in a single ``lax.scan`` loop.
    """
    n = int(a.shape[-1])
    if n == 0:
        return a
    if hermitian:
        low = jnp.linalg.cholesky(0.5 * (a + _dagger(a)))
        one = jnp.broadcast_to(jnp.eye(n, dtype=a.dtype), a.shape)
        inv_l = tri_solve_local(low, one)
        return _dagger(inv_l) @ inv_l

    width = min(_SWEEP_EXTENT, n)
    steps = -(-n // width)
    pad = steps * width - n
    if pad:                                                         # ones on the new diagonal
        a = jnp.pad(a, ((0, 0), (0, pad), (0, pad)))
        idx = jnp.arange(n, n + pad)
        a = a.at[:, idx, idx].set(jnp.asarray(1.0, dtype=a.dtype))
    one = jnp.broadcast_to(jnp.eye(width, dtype=a.dtype), (a.shape[0], width, width))

    def sweep(m, k):
        lo = k * width
        col = lax.dynamic_slice_in_dim(m, lo, width, axis=2)
        row = lax.dynamic_slice_in_dim(m, lo, width, axis=1)
        d = solve_local(lax.dynamic_slice_in_dim(col, lo, width, axis=1), one)
        right = d @ row
        left = col @ d
        m = m - col @ right
        m = lax.dynamic_update_slice_in_dim(m, left, lo, axis=2)
        m = lax.dynamic_update_slice_in_dim(m, right, lo, axis=1)
        return lax.dynamic_update_slice(m, -d, (jnp.zeros((), lo.dtype), lo, lo)), None
    out, _ = lax.scan(sweep, a, jnp.arange(steps))
    return -out[:, :n, :n]


def _on_tiles(mesh, fn, n_in: int, n_out: int):
    face = NamedSharding(mesh, _FACE)
    out_sh = face if n_out == 1 else (face,) * n_out
    return jax.jit(
        shard_map(fn, mesh=mesh, in_specs=(_FACE,) * n_in,
                  out_specs=_FACE if n_out == 1 else (_FACE,) * n_out,
                  check_vma=False),
        out_shardings=out_sh,
    )


@lru_cache(maxsize=16)
def _split_program(mesh, h: int):
    return _on_tiles(mesh, lambda a: (a[:, :h, :h], a[:, :h, h:], a[:, h:, :h], a[:, h:, h:]),
                     1, 4)


@lru_cache(maxsize=16)
def _join_program(mesh):
    return _on_tiles(mesh, lambda x, w, wl, z: _glue(x, -w, -wl, z), 4, 1)


@lru_cache(maxsize=8)
def _eye_like_program(mesh):
    """Identity stack ``(b, n, n)`` matching ``a``'s shape, dtype, and ``P(None, 'x', 'y')`` layout."""
    def make_eye(a):
        b, m, _ = a.shape
        on_diag = lax.axis_index("x") == lax.axis_index("y")
        eye_m = jnp.eye(m, dtype=a.dtype)
        tile = jnp.where(on_diag, eye_m, jnp.zeros_like(eye_m))
        return jnp.broadcast_to(tile[None, :, :], (b, m, m))
    return _on_tiles(mesh, make_eye, 1, 1)


def _gather_face_full(sub):
    """Gather local ``(b_c, m, k_loc)`` face tile across ``'y'`` then ``'x'`` (leading-axis)."""
    g = lax.all_gather(jnp.moveaxis(sub, 2, 0), "y", axis=0, tiled=True)
    g = lax.all_gather(jnp.moveaxis(g, 2, 0), "x", axis=0, tiled=True)
    return jnp.moveaxis(g, 2, 0)


def _slice_own_tile(x, rows: int, cols: int):
    x = lax.dynamic_slice_in_dim(x, lax.axis_index("x") * rows, rows, axis=1)
    return lax.dynamic_slice_in_dim(x, lax.axis_index("y") * cols, cols, axis=2)


def _run_batched_chunks(inputs, b_chunk: int, eval_chunk, init_fn):
    """Run ``eval_chunk(*sub_inputs)`` directly if ``nb <= b_chunk``, else via ``lax.scan``."""
    nb = int(inputs[0].shape[0])
    if nb <= b_chunk:
        return eval_chunk(*inputs)
    n_chunks = -(-nb // b_chunk)
    starts = lax.optimization_barrier(
        jnp.minimum(jnp.arange(n_chunks, dtype=jnp.int32) * b_chunk, nb - b_chunk))

    def step(acc, start):
        subs = tuple(lax.dynamic_slice_in_dim(x, start, b_chunk, axis=0) for x in inputs)
        part = eval_chunk(*subs)
        return jax.tree.map(
            lambda buf, val: lax.dynamic_update_slice_in_dim(buf, val, start, axis=0),
            acc, part), None

    out, _ = lax.scan(step, init_fn(), starts, unroll=1)
    return out


def _local_chol_factor(g):
    return jnp.linalg.cholesky(0.5 * (g + _dagger(g)))


def _local_chol_pair(g):
    low = _local_chol_factor(g)
    one = jnp.broadcast_to(jnp.eye(g.shape[-1], dtype=g.dtype), g.shape)
    return low, tri_solve_local(low, one)


def _local_cho_solve(a, rhs):
    low = _local_chol_factor(a)
    return tri_solve_local(low, tri_solve_local(low, rhs), transpose=True, conjugate=True)


def _local_hpd_check(a):
    return jnp.all(jnp.isfinite(_local_chol_factor(a)), axis=(-2, -1))


#: ``op -> (local_fn, n_in, n_out, is_replicated_bool_out)`` for local and gathered face ops.
_LOCAL_FACE_OPS = {
    "inv_h": (partial(block_inverse_local, hermitian=True), 1, 1, False),
    "inv_g": (partial(block_inverse_local, hermitian=False), 1, 1, False),
    "chol": (_local_chol_pair, 1, 2, False),
    "chol_factor": (_local_chol_factor, 1, 1, False),
    "tri_N": (lambda low, rhs: tri_solve_local(low, rhs, transpose=False, conjugate=False), 2, 1, False),
    "tri_C": (lambda low, rhs: tri_solve_local(low, rhs, transpose=True, conjugate=True), 2, 1, False),
    "cho_solve": (_local_cho_solve, 2, 1, False),
    "hpd_check": (_local_hpd_check, 1, 1, True),
}


@lru_cache(maxsize=32)
def _local_op_program(mesh, op: str):
    """Single-device (``p == 1``) face-layout program for ``op`` in :data:`_LOCAL_FACE_OPS`."""
    fn, n_in, n_out, is_rep = _LOCAL_FACE_OPS[op]
    if is_rep:
        return jax.jit(
            shard_map(fn, mesh=mesh, in_specs=_FACE, out_specs=P(), check_vma=False),
            out_shardings=NamedSharding(mesh, P()),
        )
    return _on_tiles(mesh, fn, n_in, n_out)


@lru_cache(maxsize=32)
def _gathered_op_program(mesh, op: str, chunk_bytes: int):
    """Whole-matrix gathered program for ``op`` in :data:`_LOCAL_FACE_OPS` with batch chunking."""
    fn, n_in, n_out, is_rep = _LOCAL_FACE_OPS[op]
    p = int(mesh.shape["x"])
    cap = max(1, int(chunk_bytes))

    def body(*args):
        nb, rows = int(args[0].shape[0]), int(args[0].shape[1])
        cols_out = int(args[-1].shape[2])
        item = int(args[0].dtype.itemsize)
        mat_bytes = max(
            1, sum(int(x.shape[1]) * p * int(x.shape[2]) * p for x in args) * item,
        )
        b_chunk = max(1, cap // mat_bytes)

        def eval_chunk(*subs):
            out = fn(*(_gather_face_full(s) for s in subs))
            if is_rep:
                return out
            return jax.tree.map(lambda x: _slice_own_tile(x, rows, cols_out), out)

        def make_init():
            if is_rep:
                return jnp.zeros((nb,), dtype=jnp.bool_)
            shape = (nb, rows, cols_out)
            return (jnp.zeros(shape, args[0].dtype) if n_out == 1
                    else tuple(jnp.zeros(shape, args[0].dtype) for _ in range(n_out)))

        out = _run_batched_chunks(args, b_chunk, eval_chunk, make_init)
        if is_rep:
            return lax.pmin(out.astype(jnp.int32), ("x", "y")).astype(jnp.bool_)
        return out

    if is_rep:
        return jax.jit(
            shard_map(body, mesh=mesh, in_specs=_FACE, out_specs=P(), check_vma=False),
            out_shardings=NamedSharding(mesh, P()),
        )
    return _on_tiles(mesh, body, n_in, n_out)


# ---------------------------------------------------------------------------
# Right-looking block-cyclic 2D Cholesky, triangular solve, and HPD check
# ---------------------------------------------------------------------------

def _pad_square_face(a, m: int, m_pad: int):
    """Pad local ``(b, m, m)`` face tiles to ``(b, m_pad, m_pad)`` with ``1`` on the global diagonal."""
    pad = m_pad - m
    if not pad:
        return a
    out = jnp.pad(a, ((0, 0), (0, pad), (0, pad)))
    idx = jnp.arange(m, m_pad)
    on_diag = lax.axis_index("x") == lax.axis_index("y")
    val = jnp.where(on_diag, jnp.asarray(1.0, a.dtype), jnp.asarray(0.0, a.dtype))
    return out.at[:, idx, idx].set(val)


def _factor_diag_local(d_full, nan):
    """Factor gathered diagonal macro-block locally without per-panel collectives."""
    l_dd = jnp.linalg.cholesky(0.5 * (d_full + _dagger(d_full)))
    step_ok = jnp.all(jnp.isfinite(l_dd), axis=(-2, -1))
    return jnp.where(step_ok[:, None, None], l_dd, nan), step_ok


def _gather_x_pair(d_strip, b_strip, b_blk: int):
    """Coalesce ``'x'`` AllGathers of diagonal block ``d_strip`` and RHS strip ``b_strip``."""
    db_full = _gather_x_rows(jnp.concatenate([d_strip, b_strip], axis=2))
    return db_full[:, :, :b_blk], db_full[:, :, b_blk:]


def _panel_bwd_solve(l_pad, x_out, stages, n_blk: int, w: int, b_blk: int, rx, zero):
    """In-place blocked 2D cyclic backward TRSM ``L^H X = Y`` over ``reversed(stages)``."""
    for j0, j1 in reversed(stages):
        rem0 = (n_blk - j0) * w
        n_st = j1 - j0
        l_stage = l_pad[:, j0 * w:, j0 * w:j1 * w]
        b_stage = x_out[:, j0 * w:j1 * w, :]
        if n_st == 1:
            l_panel = _gather_y_cols(l_stage)
            l_dd, b_j = _gather_x_pair(l_panel[:, :w, :], b_stage, b_blk)
            if j1 < n_blk:
                contrib = jnp.matmul(_dagger(l_panel[:, w:, :]), x_out[:, j1 * w:, :])
                b_j = b_j - ordered_psum(contrib, "x")
            x_j = tri_solve_local(l_dd, b_j, transpose=True, conjugate=True)
            x_own = lax.dynamic_slice_in_dim(x_j, rx * w, w, axis=1)
            x_out = lax.dynamic_update_slice_in_dim(
                x_out, x_own, jnp.int32(j0 * w), axis=1)
        else:
            rows_iota = jnp.arange(rem0, dtype=jnp.int32)
            x_sub = x_out[:, j0 * w:, :]

            def bwd_step(carry, k_rev):
                x_cur = carry
                k = (n_st - 1) - k_rev
                off = k * w
                l_col = lax.dynamic_slice_in_dim(l_stage, off, w, axis=2)
                l_col = jnp.where(rows_iota[None, :, None] >= off, l_col, zero)
                l_panel = _gather_y_cols(l_col)
                d_strip = lax.dynamic_slice_in_dim(l_panel, off, w, axis=1)
                b_strip = lax.dynamic_slice_in_dim(b_stage, off, w, axis=1)
                l_dd, b_j = _gather_x_pair(d_strip, b_strip, b_blk)
                l_21 = jnp.where(rows_iota[None, :, None] >= off + w, l_panel, zero)
                contrib = jnp.matmul(_dagger(l_21), x_cur)
                upd = ordered_psum(contrib, "x")
                x_j = tri_solve_local(
                    l_dd, b_j - upd, transpose=True, conjugate=True)
                x_own = lax.dynamic_slice_in_dim(x_j, rx * w, w, axis=1)
                x_next = lax.dynamic_update_slice_in_dim(x_cur, x_own, off, axis=1)
                return x_next, None

            x_sub, _ = lax.scan(
                bwd_step, x_sub, jnp.arange(n_st, dtype=jnp.int32), unroll=1)
            x_out = lax.dynamic_update_slice_in_dim(
                x_out, x_sub[:, :n_st * w, :], jnp.int32(j0 * w), axis=1)
    return x_out


@lru_cache(maxsize=32)
def _panel_cholesky_core(mesh, w: int, panel_cap: int, *, check_only: bool):
    """Right-looking block-cyclic 2D Cholesky returning ``L`` or ``(b,)`` HPD bool on ``P()``."""
    p = int(mesh.shape["x"])
    b_blk = p * w

    def body(a):
        nb, m, _ = int(a.shape[0]), int(a.shape[1]), int(a.shape[2])
        n_blk = -(-m // w)
        m_pad = n_blk * w
        stages = _stage_bounds(n_blk, _CHOL_MAX_STAGES)
        panel_bytes_1 = max(1, m_pad * b_blk * int(a.dtype.itemsize))
        b_chunk = max(1, min(nb, int(panel_cap) // panel_bytes_1))

        def run_chunk(a_sub):
            bc = int(a_sub.shape[0])
            rx, ry = lax.axis_index("x"), lax.axis_index("y")
            z0 = jnp.int32(0)
            a_sym = 0.5 * (a_sub + _dagger(to_transpose_partner(a_sub, p)))
            a_rem = _pad_square_face(a_sym, m, m_pad)
            l_out = None if check_only else jnp.zeros_like(a_rem)
            ok = jnp.ones((bc,), dtype=jnp.bool_)
            zero = jnp.zeros((), a_sub.dtype)
            nan = jnp.asarray(jnp.nan, a_sub.dtype)

            for j0, j1 in stages:
                rem0 = (n_blk - j0) * w
                n_st = j1 - j0
                if n_st == 1:
                    panel_y = _gather_y_cols(a_rem[:, :, :w])
                    d_full = _gather_x_rows(panel_y[:, :w, :])
                    l_dd, step_ok = _factor_diag_local(d_full, nan)
                    ok = ok & step_ok
                    if not check_only:
                        d_tile = lax.dynamic_slice(l_dd, (z0, rx * w, ry * w), (bc, w, w))
                        l_out = lax.dynamic_update_slice(
                            l_out, d_tile, (z0, jnp.int32(j0 * w), jnp.int32(j0 * w)))
                    if j1 < n_blk:
                        l_21 = _dagger(tri_solve_local(l_dd, _dagger(panel_y[:, w:, :])))
                        if not check_only:
                            l_21_own = lax.dynamic_slice_in_dim(l_21, ry * w, w, axis=2)
                            l_out = lax.dynamic_update_slice(
                                l_out, l_21_own, (z0, jnp.int32(j1 * w), jnp.int32(j0 * w)))
                        l_21_col = to_transpose_partner(l_21, p)
                        a_rem = a_rem[:, w:, w:] - jnp.matmul(l_21, _dagger(l_21_col))
                else:
                    rows_iota = jnp.arange(rem0, dtype=jnp.int32)

                    def step(carry, k):
                        a_cur, ok_cur = carry
                        off = k * w
                        col_tile = lax.dynamic_slice_in_dim(a_cur, off, w, axis=2)
                        col_tile = jnp.where(rows_iota[None, :, None] >= off, col_tile, zero)
                        panel_y = _gather_y_cols(col_tile)
                        d_strip = lax.dynamic_slice_in_dim(panel_y, off, w, axis=1)
                        d_full = _gather_x_rows(d_strip)
                        l_dd, step_ok = _factor_diag_local(d_full, nan)
                        l_panel = _dagger(tri_solve_local(l_dd, _dagger(panel_y)))
                        l_upd = jnp.where(rows_iota[None, :, None] >= off + w, l_panel, zero)
                        l_upd_col = to_transpose_partner(l_upd, p)
                        a_next = a_cur - jnp.matmul(l_upd, _dagger(l_upd_col))
                        if not check_only:
                            l_col_own = lax.dynamic_slice_in_dim(l_upd, ry * w, w, axis=2)
                            d_tile = lax.dynamic_slice(l_dd, (z0, rx * w, ry * w), (bc, w, w))
                            l_store = lax.dynamic_update_slice_in_dim(l_col_own, d_tile, off, axis=1)
                            a_next = lax.dynamic_update_slice_in_dim(a_next, l_store, off, axis=2)
                        return (a_next, ok_cur & step_ok), None

                    (a_rem, ok), _ = lax.scan(
                        step, (a_rem, ok), jnp.arange(n_st, dtype=jnp.int32), unroll=1)
                    if not check_only:
                        l_strip = a_rem[:, :, :n_st * w]
                        l_out = lax.dynamic_update_slice(
                            l_out, l_strip, (z0, jnp.int32(j0 * w), jnp.int32(j0 * w)))
                    if j1 < n_blk:
                        a_rem = a_rem[:, n_st * w:, n_st * w:]

            return ok if check_only else (l_out[:, :m, :m], ok)

        if check_only:
            ok = _run_batched_chunks(
                (a,), b_chunk, run_chunk, lambda: jnp.zeros((nb,), dtype=jnp.bool_))
            return lax.pmin(ok.astype(jnp.int32), ("x", "y")).astype(jnp.bool_)
        l_out, ok = _run_batched_chunks(
            (a,), b_chunk, run_chunk,
            lambda: (jnp.zeros_like(a), jnp.zeros((nb,), dtype=jnp.bool_)))
        ok_all = lax.pmin(ok.astype(jnp.int32), ("x", "y")) != 0
        nan = jnp.asarray(jnp.nan, a.dtype)
        return jnp.where(ok_all[:, None, None], l_out, nan)

    if check_only:
        return jax.jit(
            shard_map(body, mesh=mesh, in_specs=_FACE, out_specs=P(), check_vma=False),
            out_shardings=NamedSharding(mesh, P()),
        )
    return _on_tiles(mesh, body, 1, 1)


@lru_cache(maxsize=32)
def _panel_cho_solve_program(mesh, w: int, panel_cap: int, *, solve_bwd: bool = True):
    """Fused blocked 2D Cholesky + forward TRSM (and backward TRSM when ``solve_bwd=True``).

    Reuses ``l_dd`` and ``l_21`` from Cholesky directly inside forward TRSM with zero re-gathers
    of ``L``, coalesces ``(d_strip, b_strip)`` ``'x'`` AllGathers, shortcuts the final diagonal
    block directly into backward TRSM when ``n_st == 1``, and performs a single cross-rank
    ``pmin`` HPD check at the end of the call.
    """
    p = int(mesh.shape["x"])
    b_blk = p * w

    def body(a, rhs):
        nb, m = int(a.shape[0]), int(a.shape[1])
        nc = int(rhs.shape[2])
        n_blk = -(-m // w)
        m_pad = n_blk * w
        pad = m_pad - m
        stages = _stage_bounds(n_blk, _CHOL_MAX_STAGES)
        shortcut_last = solve_bwd and (stages[-1][1] - stages[-1][0] == 1)
        bwd_stages = stages[:-1] if shortcut_last else stages
        panel_bytes_1 = max(1, max(m_pad, nc) * b_blk * int(a.dtype.itemsize))
        b_chunk = max(1, min(nb, int(panel_cap) // panel_bytes_1))

        def run_chunk(a_sub, rhs_sub):
            bc = int(a_sub.shape[0])
            rx, ry = lax.axis_index("x"), lax.axis_index("y")
            z0 = jnp.int32(0)
            a_sym = 0.5 * (a_sub + _dagger(to_transpose_partner(a_sub, p)))
            a_rem = _pad_square_face(a_sym, m, m_pad)
            b_rem = jnp.pad(rhs_sub, ((0, 0), (0, pad), (0, 0))) if pad else rhs_sub
            l_out = jnp.zeros_like(a_rem)
            y_out = jnp.zeros_like(b_rem)
            ok = jnp.ones((bc,), dtype=jnp.bool_)
            zero = jnp.zeros((), a_sub.dtype)
            nan = jnp.asarray(jnp.nan, a_sub.dtype)

            for j0, j1 in stages:
                rem0 = (n_blk - j0) * w
                n_st = j1 - j0
                if n_st == 1:
                    panel_y = _gather_y_cols(a_rem[:, :, :w])
                    d_full, b_j = _gather_x_pair(panel_y[:, :w, :], b_rem[:, :w, :], b_blk)
                    l_dd, step_ok = _factor_diag_local(d_full, nan)
                    ok = ok & step_ok
                    y_j = tri_solve_local(l_dd, b_j)
                    if shortcut_last and j1 == n_blk:
                        x_last = tri_solve_local(l_dd, y_j, transpose=True, conjugate=True)
                        x_own = lax.dynamic_slice_in_dim(x_last, rx * w, w, axis=1)
                        y_out = lax.dynamic_update_slice_in_dim(
                            y_out, x_own, jnp.int32(j0 * w), axis=1)
                    else:
                        d_tile = lax.dynamic_slice(l_dd, (z0, rx * w, ry * w), (bc, w, w))
                        l_out = lax.dynamic_update_slice(
                            l_out, d_tile, (z0, jnp.int32(j0 * w), jnp.int32(j0 * w)))
                        y_own = lax.dynamic_slice_in_dim(y_j, rx * w, w, axis=1)
                        y_out = lax.dynamic_update_slice_in_dim(
                            y_out, y_own, jnp.int32(j0 * w), axis=1)
                    if j1 < n_blk:
                        l_21 = _dagger(tri_solve_local(l_dd, _dagger(panel_y[:, w:, :])))
                        l_21_own = lax.dynamic_slice_in_dim(l_21, ry * w, w, axis=2)
                        l_out = lax.dynamic_update_slice(
                            l_out, l_21_own, (z0, jnp.int32(j1 * w), jnp.int32(j0 * w)))
                        b_rem = b_rem[:, w:, :] - jnp.matmul(l_21, y_j)
                        l_21_col = to_transpose_partner(l_21, p)
                        a_rem = a_rem[:, w:, w:] - jnp.matmul(l_21, _dagger(l_21_col))
                else:
                    rows_iota = jnp.arange(rem0, dtype=jnp.int32)

                    def step(carry, k):
                        a_cur, b_cur, ok_cur = carry
                        off = k * w
                        col_tile = lax.dynamic_slice_in_dim(a_cur, off, w, axis=2)
                        col_tile = jnp.where(rows_iota[None, :, None] >= off, col_tile, zero)
                        panel_y = _gather_y_cols(col_tile)
                        d_strip = lax.dynamic_slice_in_dim(panel_y, off, w, axis=1)
                        b_strip = lax.dynamic_slice_in_dim(b_cur, off, w, axis=1)
                        d_full, b_j = _gather_x_pair(d_strip, b_strip, b_blk)
                        l_dd, step_ok = _factor_diag_local(d_full, nan)
                        y_j = tri_solve_local(l_dd, b_j)
                        l_panel = _dagger(tri_solve_local(l_dd, _dagger(panel_y)))
                        l_upd = jnp.where(rows_iota[None, :, None] >= off + w, l_panel, zero)
                        b_next = b_cur - jnp.matmul(l_upd, y_j)
                        y_own = lax.dynamic_slice_in_dim(y_j, rx * w, w, axis=1)
                        b_next = lax.dynamic_update_slice_in_dim(b_next, y_own, off, axis=1)
                        l_upd_col = to_transpose_partner(l_upd, p)
                        a_next = a_cur - jnp.matmul(l_upd, _dagger(l_upd_col))
                        l_col_own = lax.dynamic_slice_in_dim(l_upd, ry * w, w, axis=2)
                        d_tile = lax.dynamic_slice(l_dd, (z0, rx * w, ry * w), (bc, w, w))
                        l_store = lax.dynamic_update_slice_in_dim(l_col_own, d_tile, off, axis=1)
                        a_next = lax.dynamic_update_slice_in_dim(a_next, l_store, off, axis=2)
                        return (a_next, b_next, ok_cur & step_ok), None

                    (a_rem, b_rem, ok), _ = lax.scan(
                        step, (a_rem, b_rem, ok), jnp.arange(n_st, dtype=jnp.int32), unroll=1)
                    l_strip = a_rem[:, :, :n_st * w]
                    l_out = lax.dynamic_update_slice(
                        l_out, l_strip, (z0, jnp.int32(j0 * w), jnp.int32(j0 * w)))
                    y_out = lax.dynamic_update_slice_in_dim(
                        y_out, b_rem[:, :n_st * w, :], jnp.int32(j0 * w), axis=1)
                    if j1 < n_blk:
                        a_rem = a_rem[:, n_st * w:, n_st * w:]
                        b_rem = b_rem[:, n_st * w:, :]

            if not solve_bwd:
                return (l_out[:, :m, :m], y_out[:, :m, :]), ok
            x_out = _panel_bwd_solve(l_out, y_out, bwd_stages, n_blk, w, b_blk, rx, zero)
            return x_out[:, :m, :], ok

        if solve_bwd:
            make_init = lambda: (jnp.zeros_like(rhs), jnp.zeros((nb,), dtype=jnp.bool_))
        else:
            make_init = lambda: (
                (jnp.zeros_like(a), jnp.zeros_like(rhs)),
                jnp.zeros((nb,), dtype=jnp.bool_),
            )
        out, ok = _run_batched_chunks((a, rhs), b_chunk, run_chunk, make_init)
        ok_all = lax.pmin(ok.astype(jnp.int32), ("x", "y")) != 0
        nan = jnp.asarray(jnp.nan, a.dtype)
        return jax.tree.map(lambda x: jnp.where(ok_all[:, None, None], x, nan), out)

    return _on_tiles(mesh, body, 2, 1 if solve_bwd else 2)


@lru_cache(maxsize=16)
def _panel_tri_solve_program(mesh, w: int, panel_cap: int, trans: str):
    """Blocked 2D cyclic triangular solve ``L X = B`` (``'N'``) or ``L^H X = B`` (``'C'``)."""
    p = int(mesh.shape["x"])
    b_blk = p * w
    is_c = (trans == "C")

    def body(l_in, rhs):
        nb, m = int(l_in.shape[0]), int(l_in.shape[1])
        nc = int(rhs.shape[2])
        n_blk = -(-m // w)
        m_pad = n_blk * w
        pad = m_pad - m
        stages = _stage_bounds(n_blk, _CHOL_MAX_STAGES)
        panel_bytes_1 = max(1, max(m_pad, nc) * b_blk * int(l_in.dtype.itemsize))
        b_chunk = max(1, min(nb, int(panel_cap) // panel_bytes_1))

        def run_chunk(l_sub_in, rhs_sub):
            rx = lax.axis_index("x")
            l_pad = _pad_square_face(l_sub_in, m, m_pad)
            b_pad = jnp.pad(rhs_sub, ((0, 0), (0, pad), (0, 0))) if pad else rhs_sub
            zero = jnp.zeros((), rhs_sub.dtype)

            if not is_c:
                x_out = jnp.zeros_like(b_pad)
                b_rem = b_pad
                for j0, j1 in stages:
                    rem0 = (n_blk - j0) * w
                    n_st = j1 - j0
                    l_stage = l_pad[:, j0 * w:, j0 * w:j1 * w]
                    if n_st == 1:
                        l_panel = _gather_y_cols(l_stage)
                        l_dd, b_j = _gather_x_pair(l_panel[:, :w, :], b_rem[:, :w, :], b_blk)
                        x_j = tri_solve_local(l_dd, b_j)
                        x_own = lax.dynamic_slice_in_dim(x_j, rx * w, w, axis=1)
                        x_out = lax.dynamic_update_slice_in_dim(
                            x_out, x_own, jnp.int32(j0 * w), axis=1)
                        if j1 < n_blk:
                            b_rem = b_rem[:, w:, :] - jnp.matmul(l_panel[:, w:, :], x_j)
                    else:
                        rows_iota = jnp.arange(rem0, dtype=jnp.int32)

                        def fwd_step(carry, k):
                            b_cur = carry
                            off = k * w
                            l_col = lax.dynamic_slice_in_dim(l_stage, off, w, axis=2)
                            l_col = jnp.where(rows_iota[None, :, None] >= off, l_col, zero)
                            l_panel = _gather_y_cols(l_col)
                            d_strip = lax.dynamic_slice_in_dim(l_panel, off, w, axis=1)
                            b_strip = lax.dynamic_slice_in_dim(b_cur, off, w, axis=1)
                            l_dd, b_j = _gather_x_pair(d_strip, b_strip, b_blk)
                            x_j = tri_solve_local(l_dd, b_j)
                            l_21 = jnp.where(rows_iota[None, :, None] >= off + w, l_panel, zero)
                            b_next = b_cur - jnp.matmul(l_21, x_j)
                            x_own = lax.dynamic_slice_in_dim(x_j, rx * w, w, axis=1)
                            b_next = lax.dynamic_update_slice_in_dim(b_next, x_own, off, axis=1)
                            return b_next, None

                        b_rem, _ = lax.scan(
                            fwd_step, b_rem, jnp.arange(n_st, dtype=jnp.int32), unroll=1)
                        x_out = lax.dynamic_update_slice_in_dim(
                            x_out, b_rem[:, :n_st * w, :], jnp.int32(j0 * w), axis=1)
                        if j1 < n_blk:
                            b_rem = b_rem[:, n_st * w:, :]
                return x_out[:, :m, :]

            x_out = _panel_bwd_solve(l_pad, b_pad, stages, n_blk, w, b_blk, rx, zero)
            return x_out[:, :m, :]

        return _run_batched_chunks((l_in, rhs), b_chunk, run_chunk, lambda: jnp.zeros_like(rhs))

    return _on_tiles(mesh, body, 2, 1)


def _panel_budget(a=None, mesh=None) -> int:
    """Compile-safe static SUMMA panel budget from ``lxkit.memory.panel_budget_bytes``."""
    del a, mesh
    return memory.panel_budget_bytes(0.10, floor=_PANEL_CAP_FLOOR, ceil=_PANEL_CAP_CEIL)


def _check(a, mesh) -> tuple:
    """``(side of the mesh, whether the matrix is small enough to gather)``."""
    p, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    if a.ndim != 3 or p != py or int(a.shape[-1]) % p or int(a.shape[-2]) != int(a.shape[-1]):
        raise ValueError(
            f"GATE block_inverse_shape: got: {tuple(a.shape)} on a {p}x{py} "
            "mesh; want: 3D stack (b, n, n) of square matrices that tile a square mesh; "
            "why: the blocked face solver tiles every rank on a square mesh; fix: pad the matrix "
            "to a multiple of p with a leading batch axis, or use distrib_la.local_batch with "
            "block_inverse_local.")
    n = int(a.shape[-1])
    return p, n <= _GATHER_EXTENT or n < 2 * p


def _check_rhs(a, b, mesh) -> tuple:
    """Validate square ``a (nb, n, n)`` and RHS ``b (nb, n, k)`` on ``mesh``."""
    p, small = _check(a, mesh)
    if (b.ndim != 3 or int(b.shape[0]) != int(a.shape[0]) or int(b.shape[1]) != int(a.shape[1])
            or int(b.shape[2]) % p or b.dtype != a.dtype):
        raise ValueError(
            f"GATE block_inverse_rhs: got: a={tuple(a.shape)} ({a.dtype}), "
            f"b={tuple(b.shape)} ({b.dtype}) on {p}x{p} mesh; want: matching batch, rows, dtype, "
            "and rhs columns divisible by p.")
    return p, small


def block_cholesky_factor(a, *, mesh):
    """Cholesky factor ``L`` with ``L L^H = a`` for a positive definite face stack (no ``L^-1``).

    ``L`` is triangular in the block-cyclic order of :func:`block_tri_solve`.  Non-HPD inputs
    cleanly produce ``NaN``.  Safe to call while tracing.
    """
    p, small = _check(a, mesh)
    if int(a.shape[0]) == 0 or int(a.shape[-1]) == 0:
        return a
    if p == 1:
        return _local_op_program(mesh, "chol_factor")(a)
    if not isinstance(a, jax.core.Tracer):
        warm_mesh_cliques(mesh)
    if small:
        return _gathered_op_program(mesh, "chol_factor", _GATHER_CHUNK_BYTES)(a)
    m = int(a.shape[-1]) // p
    w = _chol_panel_width(m, p, int(a.dtype.itemsize))
    return _panel_cholesky_core(mesh, w, _CHOL_PANEL_BYTES, check_only=False)(a)


def block_tri_solve(l, b, *, mesh, trans: str = "N"):
    """Solve ``L X = B`` (``trans='N'``) or ``L^H X = B`` (``trans='C'``) for ``L`` from
    :func:`block_cholesky_factor` (or :func:`block_cholesky`)."""
    if trans not in ("N", "C"):
        raise ValueError(f"block_tri_solve: trans must be 'N' or 'C', got {trans!r}")
    p, small = _check_rhs(l, b, mesh)
    if int(b.shape[0]) == 0 or int(b.shape[1]) == 0 or int(b.shape[2]) == 0:
        return b
    op = f"tri_{trans}"
    if p == 1:
        return _local_op_program(mesh, op)(l, b)
    if not (isinstance(l, jax.core.Tracer) or isinstance(b, jax.core.Tracer)):
        warm_mesh_cliques(mesh)
    if small:
        return _gathered_op_program(mesh, op, _GATHER_CHUNK_BYTES)(l, b)
    m = int(l.shape[-1]) // p
    w = _chol_panel_width(m, p, int(l.dtype.itemsize))
    return _panel_tri_solve_program(mesh, w, _CHOL_PANEL_BYTES, trans)(l, b)


def block_cho_solve(a, b, *, mesh):
    """Solve ``A X = B`` for Hermitian positive definite face stack ``A`` (``NaN`` if non-HPD)."""
    p, small = _check_rhs(a, b, mesh)
    if int(b.shape[0]) == 0 or int(b.shape[1]) == 0 or int(b.shape[2]) == 0:
        return b
    if p == 1:
        return _local_op_program(mesh, "cho_solve")(a, b)
    if not (isinstance(a, jax.core.Tracer) or isinstance(b, jax.core.Tracer)):
        warm_mesh_cliques(mesh)
    if small:
        return _gathered_op_program(mesh, "cho_solve", _GATHER_CHUNK_BYTES)(a, b)
    m = int(a.shape[-1]) // p
    w = _chol_panel_width(m, p, int(a.dtype.itemsize))
    return _panel_cho_solve_program(mesh, w, _CHOL_PANEL_BYTES, solve_bwd=True)(a, b)


def block_hpd_check(a, *, mesh):
    """Return replicated ``(b,)`` bool on ``P()``: ``True`` iff each matrix in ``a`` is HPD."""
    p, small = _check(a, mesh)
    if int(a.shape[0]) == 0 or int(a.shape[-1]) == 0:
        if isinstance(a, jax.core.Tracer):
            return jnp.ones((int(a.shape[0]),), dtype=jnp.bool_)
        from distrib_la._collectives import device_put_process_local
        import numpy as _np
        return device_put_process_local(
            _np.ones((int(a.shape[0]),), dtype=_np.bool_), NamedSharding(mesh, P()))
    if p == 1:
        return _local_op_program(mesh, "hpd_check")(a)
    if not isinstance(a, jax.core.Tracer):
        warm_mesh_cliques(mesh)
    if small:
        return _gathered_op_program(mesh, "hpd_check", _GATHER_CHUNK_BYTES)(a)
    m = int(a.shape[-1]) // p
    w = _chol_panel_width(m, p, int(a.dtype.itemsize))
    return _panel_cholesky_core(mesh, w, _CHOL_PANEL_BYTES, check_only=True)(a)


def block_cholesky(a, *, mesh) -> tuple:
    """``(L, L^-1)`` with ``L L^H = a`` for a positive definite face stack, same layout.

    ``L`` is triangular in block-cyclic order; ``L L^H = a`` and ``L^-1 L = I`` hold to
    ``O(eps sqrt(cond))``.  ``NaN`` if not positive definite.
    """
    p, small = _check(a, mesh)
    if int(a.shape[0]) == 0 or int(a.shape[-1]) == 0:
        return a, a
    if p == 1:
        return _local_op_program(mesh, "chol")(a)
    if not isinstance(a, jax.core.Tracer):
        warm_mesh_cliques(mesh)
    if small:
        return _gathered_op_program(mesh, "chol", _GATHER_CHUNK_BYTES)(a)
    m = int(a.shape[-1]) // p
    w = _chol_panel_width(m, p, int(a.dtype.itemsize))
    eye = _eye_like_program(mesh)(a)
    return _panel_cho_solve_program(mesh, w, _CHOL_PANEL_BYTES, solve_bwd=False)(a, eye)


def _block_inverse_rec(a, mesh, p: int, panel_bytes: int):
    """Unpivoted 2x2 block recursion for non-Hermitian face stacks."""
    n = int(a.shape[-1])
    if n <= _GATHER_EXTENT or n < 2 * p:
        return _gathered_op_program(mesh, "inv_g", _GATHER_CHUNK_BYTES)(a)
    mm = partial(panel_matmul, mesh=mesh, panel_bytes=panel_bytes)
    a11, a12, a21, a22 = _split_program(mesh, (n // p) // 2)(a)
    x = _block_inverse_rec(a11, mesh, p, panel_bytes)
    del a11
    y = mm(x, a12)
    del a12
    yl = mm(a21, x)
    schur = mm(a21, y, c=a22, alpha=-1.0, beta=1.0)
    del a21, a22
    z = _block_inverse_rec(schur, mesh, p, panel_bytes)
    del schur
    w = mm(y, z)
    del y
    x11 = mm(w, yl, c=x, beta=1.0)
    del x
    wl = mm(z, yl)
    del yl
    return _join_program(mesh)(x11, w, wl, z)


def block_inverse(a, *, mesh, hermitian: bool = True):
    """Inverse of a face stack ``(b, n, n)`` at ``P(None, 'x', 'y')``, f64 or c128, same layout.

    Needs a square mesh and ``n`` a multiple of its side.  ``hermitian=True`` runs blocked 2D
    Cholesky + forward/backward triangular solves (``NaN`` if not positive definite);
    ``hermitian=False`` runs unpivoted 2x2 block recursion.  Safe to call while tracing.
    """
    p, small = _check(a, mesh)
    if int(a.shape[0]) == 0 or int(a.shape[-1]) == 0:
        return a
    op = "inv_h" if hermitian else "inv_g"
    if p == 1:
        return _local_op_program(mesh, op)(a)
    if not isinstance(a, jax.core.Tracer):
        warm_mesh_cliques(mesh)
    if small:
        return _gathered_op_program(mesh, op, _GATHER_CHUNK_BYTES)(a)
    if hermitian:
        m = int(a.shape[-1]) // p
        w = _chol_panel_width(m, p, int(a.dtype.itemsize))
        eye = _eye_like_program(mesh)(a)
        inv_a = _panel_cho_solve_program(mesh, w, _CHOL_PANEL_BYTES, solve_bwd=True)(a, eye)
        del eye
        return hermitian_part(inv_a, mesh=mesh)
    return _block_inverse_rec(a, mesh, p, _panel_budget(a, mesh))
