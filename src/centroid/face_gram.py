"""Tiled, static k+q Gram contraction for the replicated-orbital FACE owners route."""
from __future__ import annotations

import math

import jax
from jax import lax, shard_map
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
import numpy as np

from common.collectives import to_transpose_partner

_MAX_TILE_BYTES = 512 << 20


def _tile_plan(li, lj, npk, nq, nb, room):
    """Bound live panels and tile temporaries separately from the required output face."""
    # Two batched projectors, q output and its transpose partner, and temporary arrays.
    face = 16 * nq * li * lj
    cap = int(min(_MAX_TILE_BYTES, 0.10 * room, 0.5 * room - face))
    if cap <= 0:
        return None
    a = 16 * (2 * npk + 2 * nq + 4)
    b = 16 * (4 * npk * nb)
    limit = (math.isqrt(b * b + 4 * a * cap) - b) // (2 * a)
    if limit < 1:
        return None

    def extent(n):
        # Balance tiles and overlap the final edge, keeping GEMM dimensions aligned.
        if n <= limit:
            return n
        aligned = (limit // 32) * 32 if limit >= 32 else limit
        count = -(-n // aligned)
        balanced = -(-n // count)
        return min(aligned, -(-balanced // 32) * 32)

    return extent(li), extent(lj)


def gram_owner(mesh, left, right, n_log, x, t, src, ridge_d, *, room, stream):
    """Return the owner face G_q + λ_q I (Eq. 7) before batch_layout.

    x is replicated (nk, nb, ns, n_log). t and src are the existing q and
    orbital tables. ridge_d is the replicated relative ridge. The face has
    shape (nq, n_pad, n_pad) at P(None, 'x', 'y'). room is the agreed card
    budget in bytes after reserving any curvature storage.

    The optional scalar kernel reuses only the exact TRS map used to expand x.
    It makes no assumption about the TRIM projectors or the probe couplings.
    """
    from . import refine_face as rf

    nk, nb, ns = map(int, x.shape[:3])
    n_pad = int(t["n_pad"])
    kq = np.asarray(t["kq_h"], dtype=np.int32)
    nq = len(kq)
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    li, lj = n_pad // px, n_pad // py
    left, right = tuple(left), tuple(right)

    def original():
        return rf._gram_program(mesh, left, right, n_log, stream=stream)(
            x, t["kq"], t["idx_x"], t["idx_y"], ridge_d)

    # Preserve streaming and bound the static expression for each tile.
    if stream or ns != 1 or nk * nq > 128 or nk > 24:
        return original()
    _, parent, is_conj, fwd, _, _ = rf._trs_gram_schedule(
        nk, src["k_indices"], src.get("trs_parent_h"), src.get("trs_is_conj_h"))
    plan = _tile_plan(li, lj, len(fwd), nq, nb, room)
    if plan is None:
        return original()
    si, sj = plan
    ni, nj = -(-li // si), -(-lj // sj)
    if ni * nj > 65536:
        return original()
    table = tuple(tuple(map(int, row)) for row in kq)
    parents, conj_k, keep = tuple(map(int, parent)), tuple(map(bool, is_conj)), tuple(map(int, fwd))
    # _tile_plan already budgets two stacks of q outputs. This layout's
    # fused five-way concatenate re-reads the same projectors for every q.
    separate_q = nq == 5 and nk == 9 and px == py and px in (2, 3) and nb == 192
    # On three nodes the 3x3 mesh can build the upper tiles from its local
    # orbitals more cheaply than exchanging five faces per transpose.
    local_upper = separate_q and px == 3 and len(keep) == 5
    triangular = px == py and ni > 1 and not local_upper
    key = ("gram_owner", separate_q, mesh, left, right, n_log, n_pad, table, parents, conj_k, keep, plan, triangular)
    if key not in rf._PROGRAMS:
        # The only shape-dependent constants are the host schedules.
        offsets = np.asarray([(min(i * si, li - si), min(j * sj, lj - sj))
                              for i in range(ni) for j in range(i + 1 if triangular else nj)], np.int32)

        def local(values, kq_dev, idx_x, idx_y, ridge):
            lam = (ridge / float(n_log)) * rf._trace_g(values, kq_dev, left, right)
            rows = jnp.asarray(keep, dtype=jnp.int32)

            def panel(indices):
                indices_safe = jnp.minimum(indices, n_log - 1)
                panel_x = values[rows[:, None], :, 0, indices_safe[None, :]].transpose(0, 2, 1)
                return jnp.where((indices < n_log)[None, None, :], panel_x, 0.0)

            def project(xi, xj, window):
                lo, hi = window
                # One batched GEMM per window, shared by every q and both TRS partners.
                return jnp.einsum("kmi,kmj->kij", jnp.conj(xi[:, lo:hi]), xj[:, lo:hi])

            def expand(p):
                return tuple(jnp.conj(p[i]) if flip else p[i] for i, flip in zip(parents, conj_k))

            def one_tile(out, offset):
                i0, j0 = offset[0], offset[1]
                ii = lax.dynamic_slice_in_dim(idx_x, i0, si)
                jj = lax.dynamic_slice_in_dim(idx_y, j0, sj)
                xi, xj = panel(ii), panel(jj)
                al = expand(project(xi, xj, left))
                ar = al if left == right else expand(project(xi, xj, right))
                ar_c = tuple(jnp.conj(v) for v in ar)
                diag = ii[:, None] == jj[None, :]

                def one_q(q, row):
                    diagonal = jnp.where(ii < n_log, lam[q], 1.0)
                    acc = jnp.where(diag, diagonal[:, None], 0.0).astype(values.dtype)
                    # Static lookups keep k order without writing an intermediate for each k and q.
                    for k, kp in enumerate(row):
                        acc = acc + al[k] * ar_c[kp]
                    return acc

                terms = [one_q(q, row) for q, row in enumerate(table)]
                if separate_q:
                    # Prevent the five outputs from fusing into one bandwidth-heavy
                    # loop. Keep the k accumulation order and the original tile plan.
                    parts = [lax.optimization_barrier(jnp.stack([v])) for v in terms]
                    g = jnp.concatenate(parts, axis=0)
                else:
                    g = jnp.stack(terms)
                out = lax.dynamic_update_slice(out, g, (jnp.int32(0), i0, j0))
                if triangular:
                    # G[rx,ry][j,i] = conj(G[ry,rx][i,j]) for each q.
                    def write_upper(buf):
                        peer = to_transpose_partner(g, px)
                        upper = jnp.conj(jnp.swapaxes(peer, 1, 2))
                        return lax.dynamic_update_slice(buf, upper, (jnp.int32(0), j0, i0))

                    out = lax.cond(i0 > j0, write_upper, lambda buf: buf, out)
                return out, None

            out = jnp.zeros((nq, li, lj), dtype=values.dtype)
            # Keep the constant schedule out of XLA's evaluator when the
            # body separates q outputs with optimization barriers.
            schedule = lax.optimization_barrier(jnp.asarray(offsets))
            return lax.scan(one_tile, out, schedule)[0]

        rf._PROGRAMS[key] = jax.jit(shard_map(
            local, mesh=mesh, in_specs=(P(), P(), P("x"), P("y"), P()),
            out_specs=P(None, "x", "y"), check_vma=False))
    return rf._PROGRAMS[key](x, t["kq"], t["idx_x"], t["idx_y"], ridge_d)
