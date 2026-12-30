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
    "scan_ahead",
]


# ---------------------------------------------------------------------------
# Two real fields in one complex transform
# ---------------------------------------------------------------------------

def real_rows(f):
    """Orthonormal real coefficients of fields with ``f(-G-2q) = conj f(G)``: ``Re f - Im f``."""
    return f.real - f.imag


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


def scan_ahead(fetch, use, total, starts):
    """``total = use(total, fetch(start))`` for all ``starts``; the next chunk comes while one is used.

    What ``fetch`` sends between the ranks then runs behind the products in ``use`` (:func:`compiled`).
    """
    if int(starts.shape[0]) > 1:
        def step(carry, following):
            return (use(*carry), fetch(following)), None
        (total, chunk), _ = lax.scan(step, (total, fetch(starts[0])), starts[1:], unroll=1)
    else:
        chunk = fetch(starts[0])
    return use(total, chunk)


def apply_face_to_wave_rows(mat, rows, starts, width: int, p: int, *, already_mirrored: bool = False):
    """Apply face matrix ``mat (p*m, p*n)`` to ``rows`` (``n`` or pre-mirrored ``p*n``), a chunk of waves at a time."""
    from lxkit import ordered_psum_scatter
    real_mat_cplx_rows = (not jnp.iscomplexobj(mat)) and jnp.iscomplexobj(rows)
    n_g = int(rows.shape[-1])

    def fetch(start):
        start = jnp.minimum(start, n_g - width)                     # the last one starts early: rows padded to whole chunks
        blk = lax.dynamic_slice_in_dim(rows, start, width, axis=-1)     # would be a second copy, here and in the result
        return (blk if already_mirrored else mirrored(blk, p)), start

    def times(c):
        if real_mat_cplx_rows:
            both = mat @ jnp.concatenate([c.real, c.imag], axis=1)
            return lax.complex(*jnp.split(both, 2, axis=1))
        return mat @ c

    def write(out, prod, start):
        return lax.dynamic_update_slice_in_dim(
            out, ordered_psum_scatter(prod, "y", scatter_dimension=0, tiled=True), start, axis=1)

    # Written in place: stacked chunks, turned afterwards, would hold the product twice.  While a chunk is multiplied, the
    # next one comes and the product before it leaves.
    out = jnp.zeros((int(mat.shape[0]) // p, n_g), dtype=jnp.result_type(mat, rows))
    chunk, first = fetch(starts[0])
    if int(starts.shape[0]) == 1:
        return write(out, times(chunk), first)

    def use(carry, fetched):
        (out, before, at), (chunk, start) = carry, fetched
        return write(out, before, at), times(chunk), start
    return write(*scan_ahead(fetch, use, (out, times(chunk), first), starts[1:]))
