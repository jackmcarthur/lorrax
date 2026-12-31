"""Mirror-half Hermitian triangle packing for 2D-face sharded matrices ``(nq, N, N)``.

Purely linear, zero-conjugation, zero-communication pack on square meshes ``px == py``
with ``N % px == 0`` and ``B = N // px >= 2``.  Because packing is linear without
conjugation, real-weighted linear combinations (``HostQStore.combine_slots_to_device``,
device ``_collect_program``) operate directly on half-size packed buffers, halving
host RAM, disk spill size, and PCIe bandwidth.  Unpacking performs one
:func:`common.collectives.to_transpose_partner` exchange and restores exact Hermitian
matrices (both real symmetric ``float64`` and complex Hermitian ``complex128``).
"""
from __future__ import annotations

from functools import lru_cache

import jax
import jax.numpy as jnp
from jax import lax, shard_map
from jax.sharding import NamedSharding, PartitionSpec as P

_FACE = P(None, "x", "y")


def hermitian_pack_shape(n: int, mesh) -> tuple[int, int] | None:
    """Packed global face shape ``(rows, cols)`` on a square mesh ``px == py`` with ``B >= 2``.

    Every rank holds the exact same local tile of ``B * (B + 1) // 2`` elements:
    - even ``B = 2k``: local ``(k, 2k + 1)`` -> global ``(p * k, p * (2k + 1))``;
    - odd  ``B = 2k + 1``: local ``(k + 1, 2k + 1)`` -> global ``(p * (k + 1), p * B)``.
    Returns ``None`` on non-square meshes, non-divisible ``n``, or tiny tiles ``B < 2``.
    """
    if mesh is None:
        return None
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    if px != py or px <= 0 or n <= 0 or (n % px) != 0:
        return None
    b = n // px
    if b < 2:
        return None
    if b % 2 == 0:
        return px * (b // 2), px * (b + 1)
    return px * ((b + 1) // 2), px * b


@lru_cache(maxsize=8)
def pack_hermitian_face_program(mesh):
    """Pack a Hermitian face stack ``(nq, N, N)`` on ``_FACE`` to exact half ``(nq, p*h, p*w)``."""
    p = int(mesh.shape["x"])
    if p != int(mesh.shape["y"]):
        raise ValueError(f"pack_hermitian_face_program requires square mesh, got {mesh.shape}")

    def local(a):
        nq, b, _ = a.shape
        rx, ry = lax.axis_index("x"), lax.axis_index("y")
        if b % 2 == 0:
            k = b // 2
            tri_k = jnp.arange(k)[:, None] <= jnp.arange(k)[None, :]
            tl, tr, br = a[:, :k, :k], a[:, :k, k:], a[:, k:, k:]
            br_diag = jnp.diagonal(br, axis1=1, axis2=2)[:, :, None]
            p_diag = jnp.concatenate([jnp.where(tri_k[None], tl, br[:, ::-1, ::-1]), tr, br_diag], axis=2)
            if p == 1:
                return p_diag
            z = jnp.zeros((nq, k, 1), dtype=a.dtype)
            p_up = jnp.concatenate([a[:, :k, :], z], axis=2)
            p_lo = jnp.concatenate([jnp.swapaxes(a[:, :, k:], -1, -2), z], axis=2)
            return jnp.where(rx == ry, p_diag, jnp.where(rx < ry, p_up, p_lo))
        h, h_top = (b + 1) // 2, b // 2
        tri = jnp.arange(h)[:, None] <= jnp.arange(b)[None, :]
        bot_flip = jnp.concatenate([jnp.zeros((nq, 1, b), dtype=a.dtype), a[:, b - h + 1:, :][:, ::-1, ::-1]], axis=1)
        p_diag = jnp.where(tri[None], a[:, :h, :], bot_flip)
        if p == 1:
            return p_diag
        p_up = jnp.concatenate([a[:, :h_top, :], jnp.zeros((nq, 1, b), dtype=a.dtype)], axis=1)
        p_lo = jnp.swapaxes(a[:, :, h_top:], -1, -2)
        return jnp.where(rx == ry, p_diag, jnp.where(rx < ry, p_up, p_lo))

    return jax.jit(shard_map(local, mesh=mesh, in_specs=_FACE, out_specs=_FACE, check_vma=False),
                   out_shardings=NamedSharding(mesh, _FACE))


@lru_cache(maxsize=8)
def unpack_hermitian_face_program(mesh):
    """Unpack a mirror-half Hermitian face stack ``(nq, p*h, p*w)`` back to ``(nq, N, N)``."""
    from common.collectives import to_transpose_partner

    p = int(mesh.shape["x"])
    if p != int(mesh.shape["y"]):
        raise ValueError(f"unpack_hermitian_face_program requires square mesh, got {mesh.shape}")

    def local(packed):
        _, h_loc, w_loc = packed.shape
        rx, ry = lax.axis_index("x"), lax.axis_index("y")
        is_even = (w_loc == 2 * h_loc + 1)
        b = (w_loc - 1) if is_even else w_loc
        if is_even:
            k = h_loc
            r_k, c_k = jnp.arange(k)[:, None], jnp.arange(k)[None, :]
            p_tl, tr = packed[:, :, :k], packed[:, :, k:b]
            tl = jnp.where(r_k <= c_k, p_tl, jnp.conj(jnp.swapaxes(p_tl, -1, -2)))
            bl = jnp.conj(jnp.swapaxes(tr, -1, -2))
            br_u = p_tl[:, ::-1, ::-1]
            br_strict = jnp.where(r_k < c_k, br_u, jnp.conj(jnp.swapaxes(br_u, -1, -2)))
            br = jnp.where(r_k == c_k, packed[:, :, b][:, :, None], br_strict)
            d_rec = jnp.concatenate([jnp.concatenate([tl, tr], axis=2), jnp.concatenate([bl, br], axis=2)], axis=1)
            if p == 1:
                return d_rec
            partner = to_transpose_partner(packed, p)
            u_rec = jnp.concatenate([packed[:, :, :b], jnp.conj(partner[:, :, :b])], axis=1)
            l_rec = jnp.concatenate([jnp.conj(jnp.swapaxes(partner[:, :, :b], -1, -2)),
                                     jnp.swapaxes(packed[:, :, :b], -1, -2)], axis=2)
            return jnp.where(rx == ry, d_rec, jnp.where(rx < ry, u_rec, l_rec))
        h_top = b // 2
        u_full = jnp.concatenate([packed, packed[:, 1:, :][:, ::-1, ::-1]], axis=1)
        r_b, c_b = jnp.arange(b)[:, None], jnp.arange(b)[None, :]
        d_rec = jnp.where(r_b <= c_b, u_full, jnp.conj(jnp.swapaxes(u_full, -1, -2)))
        if p == 1:
            return d_rec
        partner = to_transpose_partner(packed, p)
        u_rec = jnp.concatenate([packed[:, :h_top, :], jnp.conj(partner)], axis=1)
        l_rec = jnp.concatenate([jnp.conj(jnp.swapaxes(partner[:, :h_top, :], -1, -2)),
                                 jnp.swapaxes(packed, -1, -2)], axis=2)
        return jnp.where(rx == ry, d_rec, jnp.where(rx < ry, u_rec, l_rec))

    return jax.jit(shard_map(local, mesh=mesh, in_specs=_FACE, out_specs=_FACE, check_vma=False),
                   out_shardings=NamedSharding(mesh, _FACE))


__all__ = [
    "hermitian_pack_shape",
    "pack_hermitian_face_program",
    "unpack_hermitian_face_program",
]
