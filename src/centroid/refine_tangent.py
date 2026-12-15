"""Directional derivatives of the orbitals sampled by the face objective."""
from __future__ import annotations

from functools import lru_cache

import jax
from jax import lax, shard_map
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
import numpy as np

from common.collectives import device_put_process_local
from . import es_nufft as es
from . import refine_face as face


@lru_cache(maxsize=32)
def _direct_program(mesh, pc, n_pad, point_sharded):
    """Differentiate the bounded plane-wave sum, keeping one phase tile live per direction."""
    evaluate = face._x_direct_eval_program(mesh, pc, n_pad, point_sharded)

    def push(psi, miller, live, kpts, u, directions):
        def sample(points):
            return evaluate(psi, miller, live, kpts, points)

        return lax.map(lambda d: jax.jvp(sample, (u,), (d,))[1], directions)

    return jax.jit(push)


@lru_cache(maxsize=32)
def _grid_program(mesh, chunk_bytes, streamed):
    """Evaluate d[exp(2πik·u) f(u)] on one tile and project onto all directions before advancing."""
    axes = tuple(mesh.axis_names)
    grid_spec = P(None, axes) if streamed else P(axes)

    def local(grids, kpts, u, directions, weights):
        if streamed:
            grids = grids[0]
        _, n1, n2, n3, nc = grids.shape
        block = es._point_chunk_size(len(u), weights[0].shape[1], nc, grids.dtype.itemsize, chunk_bytes)
        du = jnp.swapaxes(directions, 0, 1)                                  # (N, D, 3)

        def one_slot(args):
            grid, k = args
            flat = grid.reshape(n1 * n2 * n3, nc)

            def tangent(points, d, *stencil):
                val, dx, dy, dz = es._contract_block_val_grad(flat, n2, n3, *stencil)
                phase = jnp.exp((2j * jnp.pi) * (points @ k))
                df = (d[:, :, 0, None] * dx[:, None] + d[:, :, 1, None] * dy[:, None]
                      + d[:, :, 2, None] * dz[:, None])
                return phase[:, None, None] * (df + (2j * jnp.pi) * (d @ k)[:, :, None] * val[:, None])

            return es._scan_point_chunks(len(u), block, (u, du) + weights, tangent)

        return jnp.transpose(lax.map(one_slot, (grids, kpts)), (2, 0, 3, 1))  # (D, slots, C, N)

    return jax.jit(shard_map(
        local, mesh=mesh, in_specs=(grid_spec, P(axes), P(), P(), (P(),) * 9),
        out_specs=P(None, axes, None, None), check_vma=False))


@lru_cache(maxsize=32)
def _finish_program(mesh, nk, nb, ns, n_pad, point_sharded, layout, parts):
    """Use the value path's slot transpose and the same real-linear time reversal on each tangent."""
    if layout != "direct":
        pack = face._stream_eval_pack_program(mesh, nk, nb, ns, n_pad, parts, point_sharded, layout)
    spec = P(None, None, None, None, tuple(mesh.axis_names)) if point_sharded else P()
    out = NamedSharding(mesh, spec)

    def finish(parent, is_conj, *values):
        x = values[0] if layout == "direct" else jax.vmap(pack)(*values)
        if not point_sharded:
            x = lax.with_sharding_constraint(x, out)
        if layout == "direct":
            x = x[:, :nk]
        elif not point_sharded:
            nd, _, nc, n = x.shape
            if layout == "by_k":
                x = x.reshape(nd, mesh.devices.size, nk, nc, n).swapaxes(1, 2)
            x = x.reshape(nd, nk, -1, n)[:, :, :nb * ns].reshape(nd, nk, nb, ns, n)
        if parent is not None:
            x = jax.vmap(face._trs_expand_x, in_axes=(0, None, None))(x, parent, is_conj)
        return x

    return jax.jit(finish, out_shardings=out)


def tangent_orbitals(problem, rows, lattice, mesh, orbitals, chunk_bytes, route, budget, directions, *,
                     context=None, nufft_weights=None):
    """Apply the face orbital Jacobian in fractional coordinates without snapping the perturbation.

    Parameters
    ----------
    problem, rows, lattice, mesh, orbitals, chunk_bytes, route, budget
        Same as in refine_face._evaluate. Integer rows have shape (N, 3).
    directions : ndarray of float64, shape (D, N, 3)
        Expanded fractional displacements at every point, replicated on the mesh.
    context : tuple, optional
        Borrow (src, u, n_pad, point_sharded) from the current evaluation.
    nufft_weights : tuple, optional
        Borrow the indices, ES weights and their derivatives at u from the current evaluation.

    Returns
    -------
    jax.Array
        Complex (D, nk, nb, ns, N) replicated on q owners or the LU route.
        Mesh Cholesky pads the last axis to n_pad and shards it over both mesh axes.
    """
    n = len(rows)
    directions = np.asarray(directions, dtype=np.float64)
    if (directions.ndim != 3 or directions.shape[1:] != (n, 3)
            or not len(directions) or not np.isfinite(directions).all()):
        raise ValueError(f"face directions must be finite with shape (D, {n}, 3) and D > 0, got {directions.shape}")
    rep = NamedSharding(mesh, P())
    if context is None:
        card = face.card_bytes(mesh, budget)
        how, _, refusal = face.route_verdict(n, len(problem.kq), mesh, route, card)
        if refusal is not None:
            raise ValueError(f"GATE refine_face_route: {refusal}")
        point_sharded = how == "mesh" and face._use_mesh_cholesky(
            mesh, face.mesh_provider(mesh, face._padded_extent(n, mesh, for_mesh=True))[0])
        n_pad = face._padded_extent(n, mesh, for_mesh=point_sharded)
        src = face._orbital_source(problem, mesh, orbitals, card)
        u = device_put_process_local(np.asarray(rows, dtype=np.float64) / np.asarray(lattice), rep)
    else:
        src, u, n_pad, point_sharded = context
    du = device_put_process_local(np.ascontiguousarray(directions), rep)
    parts = []
    owned_weights = ()
    result = None
    try:
        if orbitals == "direct":
            layout = "direct"
            pc = face._direct_point_chunk(n, src["ng"], bytes_per_g=32, card=src.get("card"))
            push = _direct_program(mesh, pc, n_pad, point_sharded)
            parts.append(push(src["psi"], src["miller"], src["live"], src["kpts"], u, du))
        else:
            w, sigma = orbitals
            streamed = "u_grid_spill" in src
            layout = src["stream_layout"] if streamed else "flat"
            if nufft_weights is None or len(nufft_weights) < 9 or nufft_weights[6] is None:
                shape = src["u_grid_shape"] if streamed else src["u_grid"].shape[1:4]
                owned_weights = face._nufft_prepare_weights_program(mesh, shape, w, sigma, need_grad=True)(u)
                weights = owned_weights
            else:
                weights = tuple(nufft_weights)
            push = _grid_program(mesh, min(int(chunk_bytes), es._MAX_CHUNK_BYTES), streamed)
            if streamed:
                for si, kv in enumerate(src["slot_kpts_list"]):
                    parts.append(push(face._ensure_u_slot_resident(src, si), kv, u, du, weights))
            else:
                parts.append(push(src["u_grid"], src["slot_kpts"], u, du, weights))
        finish = _finish_program(mesh, src["nk_stored"], src["nb"], src["ns"], n_pad,
                                 point_sharded, layout, len(parts))
        result = finish(src["trs_parent"], src["trs_is_conj"], *parts)
        return result
    finally:
        for buf in (*parts, *owned_weights, du):
            if buf is not result:
                face._safe_delete_arr(buf)
        if context is None:
            face._safe_delete_arr(u)
