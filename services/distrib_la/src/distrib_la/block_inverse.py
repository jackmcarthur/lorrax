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
from jax.sharding import PartitionSpec as P

from distrib_la._panel_matmul import panel_matmul
from distrib_la.local_lu import solve_local, tri_solve_local

__all__ = ["block_cholesky", "block_inverse", "block_inverse_local"]

_FACE = P(None, "x", "y")
#: Up to this extent the matrix is gathered and inverted on every rank.
_GATHER_EXTENT = 2048
#: Columns per sweep on one device.
_SWEEP_EXTENT = 384
#: Panel budget of the products, bytes per rank.
_PANEL_BYTES = 1 << 30


def _dagger(a):
    return jnp.conj(jnp.swapaxes(a, -1, -2))


def _glue(x11, x12, x21, x22):
    return jnp.concatenate([jnp.concatenate([x11, x12], axis=2),
                            jnp.concatenate([x21, x22], axis=2)], axis=1)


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
        a = a + jnp.diag(jnp.r_[jnp.zeros(n), jnp.ones(pad)]).astype(a.dtype)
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
    return jax.jit(shard_map(fn, mesh=mesh, in_specs=(_FACE,) * n_in,
                             out_specs=_FACE if n_out == 1 else (_FACE,) * n_out,
                             check_vma=False))


@lru_cache(maxsize=None)
def _split_program(mesh, h: int):
    return _on_tiles(mesh, lambda a: (a[:, :h, :h], a[:, :h, h:], a[:, h:, :h], a[:, h:, h:]),
                     1, 4)


@lru_cache(maxsize=None)
def _join_program(mesh, hermitian: bool):
    if not hermitian:
        return _on_tiles(mesh, lambda x, w, wl, z: _glue(x, -w, -wl, z), 4, 1)
    p = int(mesh.shape["x"])
    partner = [(i * p + j, j * p + i) for i in range(p) for j in range(p)]

    def join(x, w, z):
        # The lower block is the conjugate transpose: one exchange with the mirrored rank.
        wl = _dagger(lax.ppermute(w, ("x", "y"), partner))
        return _glue(x, -w, -wl, z)
    return _on_tiles(mesh, join, 3, 1)


def _on_gathered(mesh, fn, n_out: int):
    """``fn`` on whole small matrices, the same bits on every rank; each keeps its tile."""
    def body(a):
        rows, cols = a.shape[1], a.shape[2]
        g = lax.all_gather(jnp.moveaxis(a, 2, 0), "y", axis=0, tiled=True)      # leading axis
        g = lax.all_gather(jnp.moveaxis(g, 2, 0), "x", axis=0, tiled=True)
        out = fn(jnp.moveaxis(g, 2, 0))                             # of (b, n, n)

        def tile(x):
            x = lax.dynamic_slice_in_dim(x, lax.axis_index("x") * rows, rows, axis=1)
            return lax.dynamic_slice_in_dim(x, lax.axis_index("y") * cols, cols, axis=2)
        return jax.tree.map(tile, out)
    return _on_tiles(mesh, body, 1, n_out)


@lru_cache(maxsize=None)
def _gathered_program(mesh, hermitian: bool):
    return _on_gathered(mesh, lambda g: block_inverse_local(
        0.5 * (g + _dagger(g)) if hermitian else g, hermitian=hermitian), 1)


@lru_cache(maxsize=None)
def _gathered_cholesky_program(mesh):
    def pair(g):
        low = jnp.linalg.cholesky(0.5 * (g + _dagger(g)))
        one = jnp.broadcast_to(jnp.eye(g.shape[-1], dtype=g.dtype), g.shape)
        return low, tri_solve_local(low, one)
    return _on_gathered(mesh, pair, 2)


@lru_cache(maxsize=None)
def _join_cholesky_program(mesh):
    p = int(mesh.shape["x"])
    partner = [(i * p + j, j * p + i) for i in range(p) for j in range(p)]

    def join(l1, x1, y, l2, x2, x21):
        zero = jnp.zeros_like(y)
        return (_glue(l1, zero, _dagger(lax.ppermute(y, ("x", "y"), partner)), l2),
                _glue(x1, zero, x21, x2))
    return _on_tiles(mesh, join, 6, 2)


def _check(a, mesh) -> tuple:
    """``(side of the mesh, whether the matrix is small enough to gather)``."""
    p, n = int(mesh.shape["x"]), int(a.shape[-1])
    if p != int(mesh.shape["y"]) or n % p or int(a.shape[-2]) != n:
        raise ValueError(
            f"GATE block_inverse_shape: got: {tuple(a.shape)} on a {p}x{int(mesh.shape['y'])} "
            "mesh; want: square matrices that tile a square mesh; why: the recursion halves "
            "every rank's tile; fix: pad the matrix, or use distrib_la.local_batch with "
            "block_inverse_local.")
    return p, n <= _GATHER_EXTENT or n < 2 * p


def block_cholesky(a, *, mesh) -> tuple:
    """``(L, L^-1)`` with ``L L^H = a`` for a positive definite face stack, same layout.

    ``L`` is triangular in the order of the recursion, not in that of the rows; what holds
    is the product.  Error of ``L^-1``: ``eps sqrt(cond)`` relative.  NaN if not positive
    definite.
    """
    p, small = _check(a, mesh)
    if small:
        return _gathered_cholesky_program(mesh)(a)
    mm = partial(panel_matmul, mesh=mesh, panel_bytes=_PANEL_BYTES)
    a11, a12, _, a22 = _split_program(mesh, (int(a.shape[-1]) // p) // 2)(a)
    l1, x1 = block_cholesky(a11, mesh=mesh)
    y = mm(x1, a12)
    # x1 is an explicit inverse.  One step of refinement brings the error of the Schur
    # complement back to that of a triangular solve; near-singular matrices need it.
    y = mm(x1, mm(l1, y, c=a12, alpha=-1.0, beta=1.0), c=y, beta=1.0)
    l2, x2 = block_cholesky(mm(y, y, transa="C", c=a22, alpha=-1.0, beta=1.0), mesh=mesh)
    x21 = mm(x2, mm(y, x1, transa="C"), alpha=-1.0)
    return _join_cholesky_program(mesh)(l1, x1, y, l2, x2, x21)


def block_inverse(a, *, mesh, hermitian: bool = True):
    """Inverse of a face stack ``(b, n, n)`` at ``P(None, 'x', 'y')``, f64 or c128, same layout.

    Needs a square mesh and ``n`` a multiple of its side.  See the module text for which
    matrices are served; anything else comes back as NaN.  Safe to call while tracing.
    """
    p, small = _check(a, mesh)
    n = int(a.shape[-1])
    if small:
        return _gathered_program(mesh, hermitian)(a)
    mm = partial(panel_matmul, mesh=mesh, panel_bytes=_PANEL_BYTES)
    a11, a12, a21, a22 = _split_program(mesh, (n // p) // 2)(a)
    x = block_inverse(a11, mesh=mesh, hermitian=hermitian)
    y = mm(x, a12)
    if hermitian:
        z = block_inverse(mm(a12, y, transa="C", c=a22, alpha=-1.0, beta=1.0),
                          mesh=mesh, hermitian=True)
        w = mm(y, z)
        return _join_program(mesh, True)(mm(w, y, transb="C", c=x, beta=1.0), w, z)
    yl = mm(a21, x)
    z = block_inverse(mm(a21, y, c=a22, alpha=-1.0, beta=1.0), mesh=mesh, hermitian=False)
    w = mm(y, z)
    return _join_program(mesh, False)(mm(w, yl, c=x, beta=1.0), w, mm(z, yl), z)
