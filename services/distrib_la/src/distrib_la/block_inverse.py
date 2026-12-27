"""Inverse and Cholesky pair by 2x2 block recursion: products and small gathered blocks.

A factorization with pivoting or with triangular solves waits for a network round trip per
panel: on 16 A100 in four nodes cuSOLVERMp's LU solve runs at 1.7 TF/s per GPU and its
``potrs`` at 0.7, while :func:`distrib_la.panel_matmul` keeps 17.  A positive definite
matrix needs neither.  With ``A = [[A11, A12], [A12^H, A22]]``::

    X = A11^-1,  Y = X A12,  Z = (A22 - A12^H Y)^-1,  W = Y Z,
    A^-1 = [[X + W Y^H, -W], [-W^H, Z]]

is four products of half the size and two inverses, 16/3 n^3 real flops for complex input,
two thirds of one product (small blocks: :func:`block_inverse_local`).  The halves are taken
inside every rank's own tile, that is, the rows are read as block-cyclic, so all ranks work
at every level.

Measured (n / GPUs, seconds, LU solve against this inverse, one product for scale):
11648 / 4 in one node 0.65, 0.19, 0.18; 23296 / 16 in four nodes 4.97, 0.52, 0.37.

The error is that of a Cholesky inverse, ``eps * cond(A)``.  A matrix that is not positive
definite comes back as NaN; the caller tests its final result once.  ``hermitian=False``
serves matrices whose leading blocks are safely invertible without pivoting: a positive
definite Hermitian part, or ``|1 - A| < 1``.

:func:`block_cholesky` returns ``(L, L^-1)`` with ``L L^H = A`` from six products::

    Y = L11^-1 A12,   L22 L22^H = A22 - Y^H Y,   (L^-1)_21 = -L22^-1 (Y^H L11^-1).
"""
from __future__ import annotations

from functools import lru_cache, partial

import jax
import jax.numpy as jnp
from jax import lax, shard_map
from jax.sharding import NamedSharding, PartitionSpec as P

from distrib_la._collectives import warm_mesh_cliques
from distrib_la._panel_matmul import panel_matmul
from distrib_la.local_lu import solve_local, tri_solve_local

__all__ = ["block_cholesky", "block_inverse", "block_inverse_local"]

_FACE = P(None, "x", "y")
#: Up to this extent the matrix is gathered and inverted on every rank.
_GATHER_EXTENT = 2048
#: Maximum gathered ``(b_chunk, n, n)`` workspace per rank inside :func:`_on_gathered`.
_GATHER_CHUNK_BYTES = 256 << 20
#: Columns per sweep on one device.
_SWEEP_EXTENT = 384
#: Quantized SUMMA panel budget bounds, bytes per rank.
_PANEL_CAP_FLOOR = 64 << 20
_PANEL_CAP_CEIL = 1 << 30


def _dagger(a):
    return jnp.conj(jnp.swapaxes(a, -1, -2))


def _glue(x11, x12, x21, x22):
    return jnp.concatenate([jnp.concatenate([x11, x12], axis=2),
                            jnp.concatenate([x21, x22], axis=2)], axis=1)


def _to_transpose_partner(t, p: int):
    """Move rank ``(i, j)``'s tile to ``(j, i)`` without diagonal self-``ppermute`` copies."""
    if p <= 1:
        return t
    partner = [(i * p + j, j * p + i) for i in range(p) for j in range(p) if i != j]
    moved = lax.ppermute(t, ("x", "y"), partner)
    on_diagonal = lax.axis_index("x") == lax.axis_index("y")
    return jnp.where(on_diagonal, t, moved)


def block_inverse_local(a, *, hermitian: bool = True):
    """Inverse of a stack ``(b, n, n)`` on one device; traceable (:func:`local_batch` kernels).

    Block sweeps (Gauss-Jordan without pivoting) in one loop: per block of columns ``K`` one
    small inverse ``D = A_KK^-1`` and one product ``A - A_:K D A_K:``.  Half as many flops
    again as the recursion, but a program of fixed small size, whatever ``n``.
    """
    n = int(a.shape[-1])
    width = min(_SWEEP_EXTENT, n)
    steps = -(-n // width)
    pad = steps * width - n
    if pad:                                                         # ones on the new diagonal
        a = jnp.pad(a, ((0, 0), (0, pad), (0, pad)))
        idx = jnp.arange(n, n + pad)
        a = a.at[:, idx, idx].set(jnp.asarray(1.0, dtype=a.dtype))
    one = jnp.broadcast_to(jnp.eye(width, dtype=a.dtype), (a.shape[0], width, width))

    def small(d):
        if not hermitian:
            return solve_local(d, one)
        low = tri_solve_local(jnp.linalg.cholesky(0.5 * (d + _dagger(d))), one)
        return _dagger(low) @ low

    def sweep(m, k):
        lo = k * width
        col = lax.dynamic_slice_in_dim(m, lo, width, axis=2)
        row = lax.dynamic_slice_in_dim(m, lo, width, axis=1)
        d = small(lax.dynamic_slice_in_dim(col, lo, width, axis=1))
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
def _split_program(mesh, h: int, hermitian: bool):
    if hermitian:
        return _on_tiles(mesh, lambda a: (a[:, :h, :h], a[:, :h, h:], a[:, h:, h:]), 1, 3)
    return _on_tiles(mesh, lambda a: (a[:, :h, :h], a[:, :h, h:], a[:, h:, :h], a[:, h:, h:]),
                     1, 4)


@lru_cache(maxsize=16)
def _join_program(mesh, hermitian: bool):
    if not hermitian:
        return _on_tiles(mesh, lambda x, w, wl, z: _glue(x, -w, -wl, z), 4, 1)
    p = int(mesh.shape["x"])

    def join(x, w, z):
        # The lower block is the conjugate transpose: one exchange with the mirrored rank.
        wl = _dagger(_to_transpose_partner(w, p))
        return _glue(x, -w, -wl, z)
    return _on_tiles(mesh, join, 3, 1)


def _on_gathered(mesh, fn, n_out: int, chunk_bytes: int):
    """``fn`` on whole small matrices, the same bits on every rank; each keeps its tile.

    Chunks the leading batch axis inside ``lax.scan`` whenever ``b * n * n * itemsize``
    exceeds ``chunk_bytes`` so gathered buffers stay bounded per rank.
    """
    p = int(mesh.shape["x"])
    cap = max(1, int(chunk_bytes))

    def body(a):
        b, rows, cols = int(a.shape[0]), int(a.shape[1]), int(a.shape[2])
        n = rows * p
        mat_bytes = max(1, n * n * int(a.dtype.itemsize))
        b_chunk = max(1, cap // mat_bytes)

        def gather_eval(sub):
            g = lax.all_gather(jnp.moveaxis(sub, 2, 0), "y", axis=0, tiled=True)  # leading axis
            g = lax.all_gather(jnp.moveaxis(g, 2, 0), "x", axis=0, tiled=True)
            out = fn(jnp.moveaxis(g, 2, 0))                                       # (b_chunk, n, n)

            def tile(x):
                x = lax.dynamic_slice_in_dim(x, lax.axis_index("x") * rows, rows, axis=1)
                return lax.dynamic_slice_in_dim(x, lax.axis_index("y") * cols, cols, axis=2)
            return jax.tree.map(tile, out)

        if b <= b_chunk:
            return gather_eval(a)

        n_chunks = -(-b // b_chunk)
        starts = lax.optimization_barrier(
            jnp.minimum(jnp.arange(n_chunks, dtype=jnp.int32) * b_chunk, b - b_chunk))
        out_shape = (b, rows, cols)
        init = (jnp.zeros(out_shape, a.dtype) if n_out == 1
                else tuple(jnp.zeros(out_shape, a.dtype) for _ in range(n_out)))

        def step(acc, start):
            sub = lax.dynamic_slice_in_dim(a, start, b_chunk, axis=0)
            part = gather_eval(sub)
            return jax.tree.map(
                lambda buf, val: lax.dynamic_update_slice_in_dim(buf, val, start, axis=0),
                acc, part), None

        out, _ = lax.scan(step, init, starts, unroll=1)
        return out
    return _on_tiles(mesh, body, 1, n_out)


@lru_cache(maxsize=16)
def _gathered_program(mesh, hermitian: bool, chunk_bytes: int):
    return _on_gathered(mesh, lambda g: block_inverse_local(
        0.5 * (g + _dagger(g)) if hermitian else g, hermitian=hermitian), 1, chunk_bytes)


@lru_cache(maxsize=16)
def _gathered_cholesky_program(mesh, chunk_bytes: int):
    def pair(g):
        low = jnp.linalg.cholesky(0.5 * (g + _dagger(g)))
        one = jnp.broadcast_to(jnp.eye(g.shape[-1], dtype=g.dtype), g.shape)
        return low, tri_solve_local(low, one)
    return _on_gathered(mesh, pair, 2, chunk_bytes)


@lru_cache(maxsize=16)
def _local_inverse_program(mesh, hermitian: bool):
    return _on_tiles(
        mesh,
        lambda g: block_inverse_local(
            0.5 * (g + _dagger(g)) if hermitian else g, hermitian=hermitian),
        1, 1,
    )


@lru_cache(maxsize=16)
def _local_cholesky_program(mesh):
    def pair(g):
        low = jnp.linalg.cholesky(0.5 * (g + _dagger(g)))
        one = jnp.broadcast_to(jnp.eye(g.shape[-1], dtype=g.dtype), g.shape)
        return low, tri_solve_local(low, one)
    return _on_tiles(mesh, pair, 1, 2)


@lru_cache(maxsize=16)
def _join_cholesky_program(mesh):
    p = int(mesh.shape["x"])

    def join(l1, x1, y, l2, x2, x21):
        zero = jnp.zeros_like(y)
        return (_glue(l1, zero, _dagger(_to_transpose_partner(y, p)), l2),
                _glue(x1, zero, x21, x2))
    return _on_tiles(mesh, join, 6, 2)


def _panel_budget(a, mesh) -> int:
    """Compile-safe static SUMMA panel budget from ``lxkit.memory.run().get('budget')``."""
    del a, mesh
    import math
    from lxkit import memory
    raw_b = memory.run().get("budget")
    if isinstance(raw_b, bool):
        b = None
    else:
        try:
            b = None if raw_b is None else float(raw_b)
        except (TypeError, ValueError):
            b = None
    if b is None or math.isnan(b) or b <= 0.0 or math.isinf(b):
        return _PANEL_CAP_CEIL
    return memory.snap_pow2_bucket(
        0.10 * b, floor=_PANEL_CAP_FLOOR, ceil=_PANEL_CAP_CEIL,
    )


def _check(a, mesh) -> tuple:
    """``(side of the mesh, whether the matrix is small enough to gather)``."""
    p, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    if a.ndim != 3 or p != py or int(a.shape[-1]) % p or int(a.shape[-2]) != int(a.shape[-1]):
        raise ValueError(
            f"GATE block_inverse_shape: got: {tuple(a.shape)} on a {p}x{py} "
            "mesh; want: 3D stack (b, n, n) of square matrices that tile a square mesh; "
            "why: the recursion halves every rank's tile; fix: pad the matrix to a multiple "
            "of p with a leading batch axis, or use distrib_la.local_batch with "
            "block_inverse_local.")
    n = int(a.shape[-1])
    return p, n <= _GATHER_EXTENT or n < 2 * p


def _block_cholesky_rec(a, mesh, p: int, panel_bytes: int) -> tuple:
    n = int(a.shape[-1])
    if n <= _GATHER_EXTENT or n < 2 * p:
        return _gathered_cholesky_program(mesh, _GATHER_CHUNK_BYTES)(a)
    mm = partial(panel_matmul, mesh=mesh, panel_bytes=panel_bytes)
    a11, a12, a22 = _split_program(mesh, (n // p) // 2, True)(a)
    l1, x1 = _block_cholesky_rec(a11, mesh, p, panel_bytes)
    del a11
    y = mm(x1, a12)
    # x1 is an explicit inverse.  One step of refinement brings the error of the Schur
    # complement back to that of a triangular solve; near-singular matrices need it.
    r_y = mm(l1, y, c=a12, alpha=-1.0, beta=1.0)
    del a12
    y = mm(x1, r_y, c=y, beta=1.0)
    del r_y
    schur = mm(y, y, transa="C", c=a22, alpha=-1.0, beta=1.0)
    del a22
    l2, x2 = _block_cholesky_rec(schur, mesh, p, panel_bytes)
    del schur
    # Refine X21 on L22 X21 + Y^H X1 = 0 so L^-1 keeps eps * sqrt(cond) accuracy.
    yx1 = mm(y, x1, transa="C")
    x21 = mm(x2, yx1, alpha=-1.0)
    r_x21 = mm(l2, x21, c=yx1, alpha=1.0, beta=1.0)
    del yx1
    x21 = mm(x2, r_x21, c=x21, alpha=-1.0, beta=1.0)
    del r_x21
    return _join_cholesky_program(mesh)(l1, x1, y, l2, x2, x21)


def block_cholesky(a, *, mesh) -> tuple:
    """``(L, L^-1)`` with ``L L^H = a`` for a positive definite face stack, same layout.

    ``L`` is triangular in the order of the recursion, not in that of the rows; what holds
    is the product.  Error of ``L^-1``: ``eps sqrt(cond)`` relative.  NaN if not positive
    definite.
    """
    p, small = _check(a, mesh)
    if p == 1:
        return _local_cholesky_program(mesh)(a)
    if not isinstance(a, jax.core.Tracer):
        warm_mesh_cliques(mesh)
    if small:
        return _gathered_cholesky_program(mesh, _GATHER_CHUNK_BYTES)(a)
    return _block_cholesky_rec(a, mesh, p, _panel_budget(a, mesh))


def _block_inverse_rec(a, mesh, p: int, hermitian: bool, panel_bytes: int):
    n = int(a.shape[-1])
    if n <= _GATHER_EXTENT or n < 2 * p:
        return _gathered_program(mesh, hermitian, _GATHER_CHUNK_BYTES)(a)
    mm = partial(panel_matmul, mesh=mesh, panel_bytes=panel_bytes)
    if hermitian:
        a11, a12, a22 = _split_program(mesh, (n // p) // 2, True)(a)
        x = _block_inverse_rec(a11, mesh, p, True, panel_bytes)
        del a11
        y = mm(x, a12)
        schur = mm(a12, y, transa="C", c=a22, alpha=-1.0, beta=1.0)
        del a12, a22
        z = _block_inverse_rec(schur, mesh, p, True, panel_bytes)
        del schur
        w = mm(y, z)
        x11 = mm(w, y, transb="C", c=x, beta=1.0)
        del x, y
        return _join_program(mesh, True)(x11, w, z)
    a11, a12, a21, a22 = _split_program(mesh, (n // p) // 2, False)(a)
    x = _block_inverse_rec(a11, mesh, p, False, panel_bytes)
    del a11
    y = mm(x, a12)
    del a12
    yl = mm(a21, x)
    schur = mm(a21, y, c=a22, alpha=-1.0, beta=1.0)
    del a21, a22
    z = _block_inverse_rec(schur, mesh, p, False, panel_bytes)
    del schur
    w = mm(y, z)
    del y
    x11 = mm(w, yl, c=x, beta=1.0)
    del x
    wl = mm(z, yl)
    del yl
    return _join_program(mesh, False)(x11, w, wl, z)


def block_inverse(a, *, mesh, hermitian: bool = True):
    """Inverse of a face stack ``(b, n, n)`` at ``P(None, 'x', 'y')``, f64 or c128, same layout.

    Needs a square mesh and ``n`` a multiple of its side.  See the module text for which
    matrices are served; anything else comes back as NaN.  Safe to call while tracing.
    """
    p, small = _check(a, mesh)
    if p == 1:
        return _local_inverse_program(mesh, hermitian)(a)
    if not isinstance(a, jax.core.Tracer):
        warm_mesh_cliques(mesh)
    if small:
        return _gathered_program(mesh, hermitian, _GATHER_CHUNK_BYTES)(a)
    return _block_inverse_rec(a, mesh, p, hermitian, _panel_budget(a, mesh))
