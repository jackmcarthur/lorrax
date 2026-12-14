"""Resolve the two-eV incident screening weight for the ordered optical parent."""

import jax
import jax.numpy as jnp
from common.units import RYD_TO_EV
from gw.tangential_reduction import (
    _multiplet_traces,
    _pairing,
    join_vectors,
    tile_count,
)


def bounds(g, h, tags, strengths, live, anchors, width, gate, L, eigh, *, return_finite: bool = False):
    """Return scalar and enriched lower bounds on each multiplet's resolvent energy."""
    n = g.shape[-1]
    ids = jax.vmap(lambda m: jnp.nonzero(m, size=width, fill_value=0)[0])(anchors)
    active = jnp.arange(width)[None, :] < jnp.sum(anchors, axis=-1, keepdims=True)
    ga = jnp.take_along_axis(g, ids[:, :, None], axis=1) * active[:, :, None]
    ba = (
        ga + jnp.take_along_axis(h, ids[:, :, None], axis=1) * active[:, :, None] / L**2
    )
    baa = jnp.take_along_axis(ba, ids[:, None, :], axis=2) * active[:, None, :]
    diagonal = jnp.diagonal(baa, axis1=-2, axis2=-1).real
    scale = jnp.where(
        active & (diagonal > 0),
        jax.lax.rsqrt(jnp.where(diagonal > 0, diagonal, 1.0)),
        0.0,
    )
    mat = scale[:, :, None] * baa * scale[:, None, :]
    mat = 0.5 * (mat + jnp.conj(jnp.swapaxes(mat, -1, -2)))
    s_inc = -(jnp.linalg.norm(mat, axis=(-2, -1)) + 1.0)
    sp_inc = 1.0 + jnp.arange(width, dtype=s_inc.dtype) / float(max(width, 1))
    mat = mat + jnp.eye(width, dtype=mat.dtype)[None] * (
        (~active) * (s_inc[:, None] * sp_inc[None, :])
    )[:, None, :]
    energy, u = eigh(mat)
    eigh_finite = jnp.all(jnp.isfinite(energy), axis=-1) & jnp.all(jnp.isfinite(u), axis=(-2, -1))
    n_act = jnp.sum(active, axis=-1, keepdims=True)
    live_e = jnp.arange(width)[None, :] >= (width - n_act)
    top_e = jnp.where(n_act > 0, energy[:, -1:], 0.0)
    keep = live_e & (energy > gate * top_e)
    inv = jnp.where(keep, jax.lax.rsqrt(jnp.where(keep, energy, 1.0)), 0.0)
    basis = scale[:, :, None] * u * inv[:, None, :]
    adj = basis.conj().swapaxes(-1, -2)
    x, y = adj @ ga, adj @ ba
    gv = jnp.diagonal(g, axis1=-2, axis2=-1).real
    bv = gv + jnp.diagonal(h, axis1=-2, axis2=-1).real / L**2
    potential = (abs(x) ** 2).sum(axis=1)
    overlap = gv - (y.conj() * x).sum(axis=1)
    complement = bv - (abs(y) ** 2).sum(axis=1)

    def group(label, sigma, on, g0, b0, p0, ov0, c0):
        _, gg, bb, pp, er, ei, cc = _multiplet_traces(
            label, sigma, on, g0, b0, p0, ov0.real, ov0.imag, c0
        )
        gg_safe = jnp.where(gg > 0, gg, 1.0)
        ordinary = gg_safe / jnp.where(bb > 0, bb, 1.0)
        # The represented complement goes to zero on the anchor itself. In that
        # case the independent anchor trial already gives the Galerkin bound.
        stable = cc > (32 * width * jnp.finfo(g0.dtype).eps) * bb
        extra = jnp.where(stable, (er**2 + ei**2) / jnp.where(stable, cc, 1.0), 0.0)
        enriched = jnp.maximum(ordinary, (pp + extra) / gg_safe)
        return jnp.where(on, ordinary, 0.0), jnp.where(
            on, jnp.clip(enriched, 0.0, 1.0), 0.0
        )

    low, better = jax.vmap(group)(
        tags, strengths, live, gv, bv, potential, overlap, complement
    )
    counted = jnp.sum(anchors, axis=1)
    valid = (counted > 0) & (counted <= min(n, width)) & jnp.any(keep, axis=1) & eigh_finite
    if return_finite:
        return low, better, valid, eigh_finite
    return low, better, valid


def condition_incident_gram(s, pencil, active_columns, *, gates, matrix_sharding, eigh):
    """Apply a common multiplet congruence measured on the lowest imaginary support."""
    tile = tile_count(matrix_sharding)
    _, nodes, finite, inf = _pairing(pencil[-1], active_columns, tile)
    # The distributed signed basis interleaves the finite and infinite
    # pieces by rank. Multiplet detection and the anchored bound use
    # contiguous physical support order, as on the local reference.
    lengths = (nodes.shape[-1], inf.shape[-1])
    logical_ids = jnp.arange(sum(lengths))
    tiled_ids = join_vectors(jnp.split(logical_ids, [lengths[0]]), tile)
    order = jnp.argsort(tiled_ids)

    def cols(value):
        return value[..., order] if tile > 1 else value

    def gram(value):
        return value[:, order][:, :, order] if tile > 1 else value

    live = jnp.concatenate((finite, inf), axis=1)
    point = jnp.concatenate((nodes, jnp.zeros_like(inf, dtype=nodes.dtype)), axis=1)
    tag = jnp.concatenate(
        (nodes, jnp.full_like(inf, jnp.inf, dtype=nodes.dtype)), axis=1
    )
    native = cols(s["scale"])
    safe = jnp.where(native > 0, native, 1.0)
    even = jnp.linalg.norm(cols(s["o_w"]), axis=-2) / safe
    total = (
        jnp.linalg.norm(cols(s["o_w"]) + point[:, None, :] * cols(s["o_v"]), axis=-2)
        / safe
    )
    strength = jnp.where(
        point.real != 0, jnp.where(point.imag < 0, jnp.sqrt(total), total), even
    )
    strength = jnp.where((point.real == 0) & (point.imag < 0), 0.0, strength)
    imag = (point.real == 0) & (point.imag > 0) & live
    first = jnp.min(jnp.where(imag, point.imag, jnp.inf), axis=-1, keepdims=True)
    anchor = imag & (point.imag == first)
    nominal = (int(s["o_w"].shape[-2]) + 3) // 4
    buffer = min(s["h_vv"].shape[-1], 1 << max(0, nominal - 1).bit_length())
    _, filtered, valid, eigh_finite = bounds(
        gram(s["h_vv"]),
        gram(s["h_ww"]),
        tag,
        strength,
        live,
        anchor,
        buffer,
        gates["normalized_gram_keep"]["threshold"],
        2.0 / RYD_TO_EV,
        eigh,
        return_finite=True,
    )
    mean = filtered.sum(axis=-1, keepdims=True) / jnp.maximum(
        1, live.sum(axis=-1, keepdims=True)
    )
    factor = jnp.sqrt(
        jnp.where(mean > 0, filtered / jnp.where(mean > 0, mean, 1.0), 1.0)
    )
    if tile > 1:
        factor = factor[:, tiled_ids]
    for key in ("h_vv", "h_ww", "h_wv", "g_vv", "g_ww", "g_wv"):
        s[key] = factor[:, :, None] * s[key] * factor[:, None, :]
    for key in ("o_v", "o_w"):
        s[key] = s[key] * factor[:, None, :]
    s["scale"] = s["scale"] * factor
    s["diagonal_ok"] = s["diagonal_ok"] & valid
    s["incident_eigh_finite"] = eigh_finite
    return s
