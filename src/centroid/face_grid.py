"""Single-pass orbital sampling and pullback for resident FACE q owners."""
from __future__ import annotations

import jax
from jax import lax, shard_map
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
import numpy as np

from . import es_nufft as es
from . import refine_face as face


def _forward(mesh, w, sigma, chunk_bytes):
    """Sample values and their three fractional-coordinate derivatives per local grid slot."""
    chunk = min(max(int(chunk_bytes), 1), es._MAX_CHUNK_BYTES)
    key = ("face_grid_forward", mesh, w, sigma, chunk)
    if key not in face._PROGRAMS:
        beta = es.default_beta(w, sigma)
        slots = P(tuple(mesh.axis_names))

        def local(grids, kpts, u):
            weights = es.prepare_eval_weights(u, grids.shape[1:4], w=w, beta=beta, need_grad=True)

            def one(pair):
                grid, k = pair
                val, dv = es.eval_and_grad_nufft(
                    grid, u, w=w, sigma=sigma, beta=beta, chunk_bytes=chunk, weights=weights)
                phase = jnp.exp((2j * jnp.pi) * (u @ k))
                x = val * phase[None, :]
                dx = dv * phase[None, None, :] + ((2j * jnp.pi) * k)[:, None, None] * x[None]
                return x, dx

            return lax.map(one, (grids, kpts))

        face._PROGRAMS[key] = jax.jit(shard_map(
            local, mesh=mesh, in_specs=(slots, slots, P()), out_specs=(slots, slots), check_vma=False))
    return face._PROGRAMS[key]


def _layout(src, mesh):
    """Replicate only values. Fold the orbital cotangent back onto the original grid slots."""
    nk, nb, ns = src["nk_stored"], src["nb"], src["ns"]
    key = ("face_grid_layout", mesh, nk, nb, ns)
    if key not in face._PROGRAMS:
        nc = nb * ns
        _, width, padded, slots = face._kb_grid_layout(nk, nc, int(mesh.devices.size))
        by_slot = P(tuple(mesh.axis_names))

        def expand(raw, parent, is_conj):
            x = raw.reshape(nk, padded, -1)[:, :nc].reshape(nk, nb, ns, -1)
            return face._trs_expand_x(x, parent, is_conj) if parent is not None else x

        def fold(gx, parent, is_conj):
            g = face._trs_fold_gx(gx, parent, is_conj, nk) if parent is not None else gx
            g = g.reshape(nk, nc, -1)
            if padded > nc:
                g = jnp.pad(g, ((0, 0), (0, padded - nc), (0, 0)))
            return g.reshape(slots, width, -1)

        def apply(g, dx):
            def one(acc, pair):
                gs, ds = pair
                # FACE uses δJ = Re sum gX * δX in the complex orbital coordinates.
                dot = jnp.real(gs)[None] * jnp.real(ds) - jnp.imag(gs)[None] * jnp.imag(ds)
                return acc + jnp.sum(dot, axis=1).T, None

            grad, _ = lax.scan(one, jnp.zeros((g.shape[-1], 3), jnp.float64), (g, dx))
            return face._agreed_sum_2d(grad, mesh)

        face._PROGRAMS[key] = (
            jax.jit(expand, out_shardings=NamedSharding(mesh, P())),
            jax.jit(fold, out_shardings=NamedSharding(mesh, by_slot)),
            jax.jit(shard_map(apply, mesh=mesh, in_specs=(by_slot, by_slot), out_specs=P(), check_vma=False)),
        )
    return face._PROGRAMS[key]


def sample(src, u, n_q, mesh, orbitals, chunk_bytes, card):
    """Sample at fractional points u (N, 3) for an owner gradient, or return None to use two passes.

    The replicated values have shape (nk, nb, ns, N). The derivative scratch has
    shape (slots, 3, channels_per_slot, N) sharded over slots. The caller frees
    both at the end of this evaluation, including after a rejected trial.
    """
    if orbitals == "direct" or "u_grid" not in src or "u_grid_spill" in src:
        return None
    grid = src["u_grid"]
    n = int(u.shape[0])
    ranks = int(mesh.devices.size)
    # Use the actual padded grid layout for sharded fields. A local slot gets
    # cheaper at high P but the expanded orbital table stays fully replicated.
    # Count both the padded gather and the full-k table on each device.
    packed = grid.shape[0] * grid.shape[-1] * n * grid.dtype.itemsize
    local = packed // ranks
    expanded = src["nk"] * src["nb"] * src["ns"] * n * grid.dtype.itemsize
    reserve = 8 * local + packed + expanded
    owned = face._owners_matrix_bytes(face._padded_extent(n, mesh), n_q, ranks)
    if not (reserve <= 0.03 * card and owned + reserve <= 0.5 * card):
        return None
    w, sigma = orbitals
    expand, _, _ = _layout(src, mesh)
    raw, dx = _forward(mesh, int(w), float(sigma), chunk_bytes)(grid, src["slot_kpts"], u)
    try:
        x = expand(raw, src["trs_parent"], src["trs_is_conj"])
    except Exception:
        face._safe_delete_arr(dx)
        face._safe_delete_arr(raw)
        raise
    if x is not raw:
        face._safe_delete_arr(raw)
    return x, dx


def pull(src, gx, dx, mesh):
    """Apply the slot-sharded derivatives to replicated gX and return host dJ/du (N, 3)."""
    _, fold, apply = _layout(src, mesh)
    g = fold(gx, src["trs_parent"], src["trs_is_conj"])
    out = None
    try:
        out = apply(g, dx)
        return np.asarray(out.addressable_data(0), dtype=np.float64)
    finally:
        if out is not g:
            face._safe_delete_arr(out)
        if g is not gx:
            face._safe_delete_arr(g)
