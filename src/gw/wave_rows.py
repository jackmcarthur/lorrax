"""Distributed plane-wave row helpers shared by the band tail and forces.

Rows of plane-wave coefficients ``(k, n, n_G)`` are split over all ranks on the
``('x', 'y')`` mesh (``P(None, ('x', 'y'), None)``), while matrices between row
sets are distributed as 2D faces (``P(None, 'x', 'y')``).  This L1 module owns
the mesh-compiled row/face movement primitives and the 2-for-1 real-row pairing
helpers used by both :mod:`gw.band_tail_fields` and :mod:`gw.forces`.
"""
from __future__ import annotations

from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, shard_map
from jax.sharding import NamedSharding, PartitionSpec as P

__all__ = [
    "real_rows",
    "real_rows_sharded_program",
    "pair_rows",
    "unpair_rows",
    "from_real_rows",
    "pair_real_rows",
    "pack_real_pairs",
    "unpack_real_pairs",
    "mirrored",
    "wave_chunks",
    "padded",
    "pad_leading_to_mesh",
    "compiled",
    "apply_face_to_wave_rows",
    "wave_rows_product",
]


# ---------------------------------------------------------------------------
# Two real fields in one complex transform
# ---------------------------------------------------------------------------

def real_rows(f):
    """Orthonormal real coefficients of fields with ``f(-G-2q) = conj f(G)``: ``Re f - Im f``."""
    return f.real - f.imag


def real_part_rows(x, partner):
    """The :func:`real_rows` of ``Re f(r)`` for any functions ``f``; ``partner``: the place of ``-G - 2q``."""
    m = jnp.take(x, partner, axis=-1)
    return 0.5 * ((x.real - x.imag) + (m.real + m.imag))


def pair_rows(x):
    """``(2 b, n_G)`` complex rows of real fields to ``b`` complex fields."""
    return x[..., 0::2, :] + 1j * x[..., 1::2, :]


def unpair_rows(r, partner):
    """The :func:`real_rows` of both fields of every pair, in their old order."""
    m = jnp.take(r, partner, axis=-1)
    a = 0.5 * ((r.real + m.real) - (r.imag - m.imag))
    b = 0.5 * ((r.imag + m.imag) + (r.real - m.real))
    return jnp.stack([a, b], axis=-2).reshape(*r.shape[:-2], 2 * r.shape[-2], r.shape[-1])


def from_real_rows(row, partner):
    """Reconstruct even complex fields ``F(-G-2q) = conj F(G)`` from :func:`real_rows`."""
    m = jnp.take(row, partner, axis=-1)
    return 0.5 * lax.complex(row + m, m - row)


def pair_real_rows(h, partner):
    """:func:`pair_rows` of fields given by their :func:`real_rows`."""
    return pair_rows(from_real_rows(h, partner))


def pack_real_pairs(x):
    """Pack pairs along axis 0 into ``x[0::2] + 1j * x[1::2]`` (zero-padding odd length).

    Returns ``(paired, n_padded)`` with leading length ``n_padded // 2``.
    """
    m = int(x.shape[0])
    pad = m % 2
    if pad:
        x = jnp.pad(x, ((0, 1),) + ((0, 0),) * (x.ndim - 1))
    even, odd = x[0::2], x[1::2]
    paired = lax.complex(even, odd) if not jnp.iscomplexobj(x) else (even + 1.0j * odd)
    return paired, m + pad


def unpack_real_pairs(x, m: int, *, axis: int = 0):
    """Unpack paired ``(real, imag)`` along ``axis`` back to real length ``m``."""
    stacked = jnp.stack([x.real, x.imag], axis=axis + 1)
    shape = (*x.shape[:axis], x.shape[axis] * 2, *x.shape[axis + 1:])
    unpacked = stacked.reshape(shape)
    return unpacked if shape[axis] == m else lax.slice_in_dim(unpacked, 0, m, axis=axis)


# ---------------------------------------------------------------------------
# Field/orbital row assembly on the 2D ('x', 'y') mesh
# ---------------------------------------------------------------------------

def mirrored(rows, p: int):
    """Rows ``(n, n_G)`` of this rank to all rows of block ``y``: ``(p n, n_G)``."""
    from common.collectives import to_transpose_partner
    return to_transpose_partner(lax.all_gather(rows, "y", axis=0, tiled=True), p)


def wave_chunks(n_g: int, bytes_per_wave: float) -> tuple:
    """``(width, starts)`` of equal chunks of plane waves bounded by ``<= 256 MiB``."""
    import runtime.tiles as _tiles
    cap = min(int(_tiles.TILE_BYTES), int(_tiles.PJRT_DOUBLE_BUF_BYTES))
    width = _tiles.tile_units(bytes_per_wave, n_g, cap_bytes=cap, balanced=True)
    return width, lax.optimization_barrier(jnp.arange(0, n_g, width))


def padded(a, width: int):
    """Zeros behind the last axis up to a multiple of ``width``."""
    return jnp.pad(a, [(0, 0)] * (a.ndim - 1) + [(0, -a.shape[-1] % width)])


def pad_leading_to_mesh(arr: np.ndarray, p_sz, pad_val=0) -> np.ndarray:
    """Pad leading axis of host array ``arr`` to a positive multiple of ``p_sz`` (int or ``Mesh``)."""
    a = np.asarray(arr)
    p = int(p_sz) if isinstance(p_sz, (int, np.integer)) else int(p_sz.size)
    if p <= 0:
        raise ValueError(f"pad_leading_to_mesh: p_sz must be positive, got {p}")
    n = int(a.shape[0])
    n_pad = max(p, -(-n // p) * p)
    if n_pad == n:
        return np.ascontiguousarray(a)
    out = np.full((n_pad, *a.shape[1:]), pad_val, dtype=a.dtype)
    out[:n] = a
    return out


def compiled(mesh, fn, in_specs, out_specs, **options):
    """Compile a ``shard_map`` program on ``mesh`` via ``distrib_la.cuda_lhs_jit``."""
    from distrib_la import cuda_lhs_jit
    shardings = jax.tree.map(lambda spec: NamedSharding(mesh, spec), out_specs,
                             is_leaf=lambda x: isinstance(x, P))
    return cuda_lhs_jit(mesh, shard_map(fn, mesh=mesh, in_specs=in_specs, out_specs=out_specs,
                                        check_vma=False), out_shardings=shardings, **options)


@lru_cache(maxsize=8)
def real_rows_sharded_program(mesh, spec=P(None, ("x", "y"), None)):
    """Cached ``shard_map`` program computing :func:`real_rows` on sharding ``spec``."""
    return compiled(mesh, real_rows, (spec,), spec)


def _panels(n_g: int, bytes_per_wave: float) -> tuple:
    """``(width, n)``: ``n`` equal panels of plane waves of at most 256 MiB; the last one starts early."""
    import runtime.tiles as _tiles
    cap = min(int(_tiles.TILE_BYTES), int(_tiles.PJRT_DOUBLE_BUF_BYTES))
    width = _tiles.tile_units(bytes_per_wave, n_g, cap_bytes=cap, balanced=True)
    return width, -(-n_g // width)


def _over_panels(rows, p: int, width: int, n_panel: int, multiply, out, left=None):
    """``out = multiply(out, j, c, a)`` for every panel ``j`` of plane waves.

    ``c``: its waves of the rows ``(n, n_G)`` of a mesh column; ``a``: those of the rows ``left (m, n_G)`` of a mesh row,
    zero where the last panel repeats waves of the one before; None without ``left``.

    A panel is multiplied while the next one changes sides and the one after it is gathered.  Both factors are gathered
    at once: the scheduler hides two transfers behind a product, and between nodes the exchange takes as long as one.
    """
    from common.collectives import to_transpose_partner
    n_g, m = int(rows.shape[-1]), 0 if left is None else int(left.shape[0])

    def gathered(j):
        at = jnp.minimum(j * width, n_g - width)
        mine = lax.dynamic_slice_in_dim(rows, at, width, axis=-1)
        if left is None:
            return lax.all_gather(mine, "y", axis=0, tiled=True), None
        a = lax.dynamic_slice_in_dim(left, at, width, axis=-1)
        if n_panel * width > n_g:
            a = jnp.where(jnp.arange(width) + at >= j * width, a, 0)
        both = lax.all_gather(jnp.concatenate([a, mine]), "y", axis=0)
        return both[:, m:].reshape(-1, width), both[:, :m].reshape(-1, width)

    def after(coming):
        return to_transpose_partner(coming[0], p), coming[1]

    now = after(gathered(0))
    if n_panel > 1:
        coming = gathered(1)

        def step(carry, j):
            out, now, coming = carry
            ahead = after(coming), gathered(j + 2)
            return (multiply(out, j, *now), *ahead), None

        if n_panel > 2:
            steps = lax.optimization_barrier(jnp.arange(n_panel - 2, dtype=jnp.int32))
            (out, now, coming), _ = lax.scan(step, (out, now, coming), steps, unroll=1)
        ahead = after(coming)
        out, now = multiply(out, n_panel - 2, *now), ahead
    return multiply(out, n_panel - 1, *now)


def apply_face_to_wave_rows(mat, rows, p: int, *, already_mirrored: bool = False):
    """The rows ``(m, n_G)`` of this rank of the face ``mat (p m, p n)`` times the rows ``(n, n_G)`` of all ranks.

    ``already_mirrored``: ``rows (p n, n_G)`` are those of the mesh column.
    """
    from lxkit import ordered_psum_scatter
    n_g, dtype = int(rows.shape[-1]), jnp.result_type(mat, rows)
    real_mat_cplx_rows = (not jnp.iscomplexobj(mat)) and jnp.iscomplexobj(rows)
    width, n_panel = _panels(n_g, float(dtype.itemsize) * float(mat.shape[0] + mat.shape[1]))

    def multiply(out, j, c, _a=None):
        if real_mat_cplx_rows:
            prod = lax.complex(*jnp.split(mat @ jnp.concatenate([c.real, c.imag], axis=1), 2, axis=1))
        else:
            prod = mat @ c
        part = ordered_psum_scatter(prod, "y", scatter_dimension=0, tiled=True)
        return lax.dynamic_update_slice_in_dim(out, part, jnp.minimum(j * width, n_g - width), axis=1)

    # Written in place: stacked panels, turned afterwards, would hold the product twice.
    out = jnp.zeros((int(mat.shape[0]) // p, n_g), dtype=dtype)
    if not already_mirrored:
        return _over_panels(rows, p, width, n_panel, multiply, out)

    def one(out, j):
        at = jnp.minimum(j * width, n_g - width)
        return multiply(out, j, lax.dynamic_slice_in_dim(rows, at, width, axis=-1)), None
    return lax.scan(one, out, lax.optimization_barrier(jnp.arange(n_panel, dtype=jnp.int32)), unroll=1)[0]


def wave_rows_product(left, right, p: int, *, conj: bool = False):
    """``left right^T`` as the face ``(p m, p n)``: the rows ``left (m, n_G)`` of a mesh row, ``right (n, n_G)`` of a mesh column.

    ``conj``: with the conjugate of ``left``, taken panel by panel.
    """
    (m, n_g), n = left.shape, int(right.shape[0])
    dtype = jnp.result_type(left, right)
    width, n_panel = _panels(n_g, float(dtype.itemsize) * float(p * (m + n)))

    return _over_panels(right.astype(dtype), p, width, n_panel, lambda out, j, c, a: out + (jnp.conj(a) if conj else a) @ c.T,
                        jnp.zeros((p * m, p * n), dtype=dtype), left.astype(dtype))
