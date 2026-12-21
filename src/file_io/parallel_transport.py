"""SlabIO artifact for the fixed-gauge parallel-transport head data.

This module owns the whole preprocessing transaction. It streams one raw IBZ
centre and one positive neighbour at a time, writes compact links, then
re-reads those links through SlabIO for symmetry unfolding and fourth-order
connection construction. No wavefunction survives the streamed link stage,
and every HDF5 payload or metadata item crosses the SlabIO public API.
"""
from __future__ import annotations

from contextlib import nullcontext
from functools import lru_cache, partial
import logging
import os
from pathlib import Path

import jax
from lxkit import ordered_sum
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P

from common.parallel_transport import (
    band_storage_extent,
    build_g_table_index,
    build_neighbor_table,
    link_connection,
    link_covariant_derivative_diagonal,
    link_stencil,
    g_wrap_for_step,
    lookup_g_wrap_indexed,
    make_cross_k_overlap,
    make_distributed_band_matmul,
    MIN_STENCIL_POINTS,
    COLLAPSED_AXIS,
    collapsed_axes,
    link_stencil_orders,
    undersampled_link_axes,
)
from common.log import get_logger, message as log_message
from common.wfn_layout import band_sphere_spec
from file_io.slab_io import SlabIO

log = get_logger(__name__)


#: 5: the velocity is the one operator v = i[H, r]; schemas <= 4 may hold
#: the retired p - i[V_NL, r] assembly and are refused by every reader.
SCHEMA_VERSION = 5
LINKS_DATASET = "links_ibz"
SINGULAR_VALUES_DATASET = "singular_values_ibz"
CONNECTION_REDUCED_DATASET = "berry_connection_reduced"
CONNECTION_CART_DATASET = "berry_connection_cart"
VELOCITY_DFT_DATASET = "velocity_dft_cart"
#: ``p`` alone (no V_NL, no V_U), same layout; optional (newer artifacts).
VELOCITY_KINETIC_DATASET = "velocity_kinetic_cart"
HUBBARD_PROVENANCE_ATTR = "hubbard_provenance_utf8"
#: ``(3, nk, nb, nb)`` band matrix of the reduced-coordinate position
#: ``b_a . r`` on every COLLAPSED axis a (one mesh point; a vacuum direction),
#: zero on the stencil axes.  The connection along a collapsed axis, and the
#: operator whose commutator is the covariant derivative there.
COLLAPSED_POSITION_DATASET = "collapsed_position_reduced"
ENERGIES_DATASET = "dft_energies_ry_full"
OCCUPATIONS_DATASET = "dft_occupations_full"

@lru_cache(maxsize=8)
def _moveaxis_k_dir_fn(mesh):
    """Rank-local transpose ``(nk, 3, nb, nb) -> (3, nk, nb, nb)`` at ``P(None, None, 'x', 'y')``."""
    block_sharding = NamedSharding(mesh, P(None, None, "x", "y"))

    @partial(jax.jit, out_shardings=block_sharding)
    def _move(x):
        return jnp.moveaxis(x, 1, 0)

    return _move


def _pt_face_matmuls(mesh, nb: int):
    """Return ``(matmul, matmul_adj)`` for ``(nk, nb, nb)`` faces at ``P(None, 'x', 'y')``.

    On square meshes with mesh-padded ``nb``, uses bounded 2D SUMMA
    :func:`distrib_la.panel_matmul` (avoiding full ``P(None, 'x', None)``
    all-gathers and exposing ``transb='C'`` for single-product ``L diag(E) L^H``).
    Falls back to :func:`make_distributed_band_matmul` on unpadded test shapes.
    """
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    if px == py and int(nb) > 0 and int(nb) % px == 0:
        from distrib_la import panel_matmul
        from runtime.tiles import TILE_BYTES
        bm = partial(panel_matmul, mesh=mesh, panel_bytes=TILE_BYTES)
        bm_adj = partial(panel_matmul, mesh=mesh, panel_bytes=TILE_BYTES, transb="C")
        return bm, bm_adj
    return make_distributed_band_matmul(mesh, n_batch_axes=1), None


@lru_cache(maxsize=None)
def _stack_faces_fn(mesh):
    def _stack_faces(*faces):
        return jnp.stack(faces)

    return jax.jit(
        _stack_faces, out_shardings=NamedSharding(mesh, P(None, "x", "y")))


@lru_cache(maxsize=None)
def _concat_centres_fn(mesh, nd: int):
    nd_eff = max(int(nd), 1)

    def _concat_centres(*chunks):
        flat = chunks[0] if len(chunks) == 1 else jnp.concatenate(chunks, axis=0)
        return flat.reshape((flat.shape[0] // nd_eff, nd_eff) + flat.shape[1:])

    return jax.jit(
        _concat_centres,
        out_shardings=NamedSharding(mesh, P(None, None, "x", "y")))


def _contract_band_edge(bra_g, ket_g, *, px: int, py: int, axes, nbx: int, nby: int,
                        ns: int, gs: int, n_panels: int, width: int):
    """Contract G-slabbed ``(nb_pad, ns, gs)`` bra/ket into one ``(nbx, nby)`` band tile."""
    from common.contract_bands import reduce_scatter_to_band_block

    if px * py == 1:
        return jnp.einsum("bsg,nsg->bn", bra_g, ket_g, optimize=True)
    if n_panels == 1:
        part = jnp.einsum("bsg,nsg->bn", bra_g, ket_g, optimize=True)
        return reduce_scatter_to_band_block(part, px=px, py=py, axes=axes)
    bra_rows = bra_g.reshape(px, nbx, ns, gs)

    def _panel(j, acc):
        idx = j * width + jnp.arange(width, dtype=jnp.int32)
        bra = jnp.take(bra_rows, idx, axis=1, mode="fill", fill_value=0).reshape(
            px * width, ns, gs)
        part = jnp.einsum("bsg,nsg->bn", bra, ket_g, optimize=True)
        return jax.lax.dynamic_update_slice_in_dim(
            acc, reduce_scatter_to_band_block(part, px=px, py=py, axes=axes),
            j * width, axis=0)

    return jax.lax.fori_loop(
        0, n_panels, _panel,
        jnp.zeros((n_panels * width, nby), bra_g.dtype))[:nbx, :]


@lru_cache(maxsize=None)
def _tile_overlap_scan_fn(mesh):
    """Fused tile overlap scan using O(1/P) G-slab all_to_all + local GEMM + reduce_scatter.

    Streams centres (outer scan) and directions (inner scan) directly from band-sharded
    spheres ``P(None, ('x','y'), None, None)``, matching ``common.mtxel_sweep``'s O(1/P)
    pattern and eliminating the O(1/sqrt(P)) band-gather traffic per tile. Returns
    ``(m_c * nd, nb_pad, nb_pad)`` at ``P(None, 'x', 'y')`` ready for batched polar.
    """
    from common.collectives import warm_mesh_cliques
    from common.contract_bands import bands_to_contraction_slabs
    from runtime.tiles import tile_units

    warm_mesh_cliques(mesh)
    axes = ("x", "y")
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    n_ranks = px * py
    sphere_spec = band_sphere_spec()
    sphere_sh = NamedSharding(mesh, sphere_spec)
    out_sh = NamedSharding(mesh, P(None, "x", "y"))

    def _scan_body(center_tile, neighbor_tile, c_indices, neigh_idx, g_idx, g_val):
        nb_loc, ns, ngkmax = (int(v) for v in center_tile.shape[1:])
        nb_pad = nb_loc * n_ranks
        nbx, nby = nb_pad // px, nb_pad // py
        gc = -(-ngkmax // n_ranks) * n_ranks
        gs = gc // n_ranks
        row_bytes = 2 * px * nb_pad * int(center_tile.dtype.itemsize)
        fit = tile_units(row_bytes, nbx)
        n_panels = -(-nbx // fit)
        width = -(-nbx // n_panels)

        def _one_center(_, c_xs):
            c_i, n_ids_c, g_idx_c, g_val_c = c_xs
            center_loc = jax.lax.dynamic_slice_in_dim(center_tile, c_i, 1, axis=0)
            center_g = (center_loc[0] if n_ranks == 1 else
                        bands_to_contraction_slabs(
                            center_loc, band_axis=1, slab_axis=3, carrier=gc, axes=axes)[0])
            bra_g = jnp.conj(center_g)

            def _one_dir(_, d_xs):
                n_i, g_i, g_v = d_xs
                neighbor_loc = jax.lax.dynamic_slice_in_dim(neighbor_tile, n_i, 1, axis=0)
                neighbor = jnp.take(neighbor_loc, g_i, axis=-1)
                neighbor = jnp.where(
                    g_v[None, None, None, :], neighbor,
                    jnp.zeros((), dtype=neighbor.dtype))
                ket_g = (neighbor[0] if n_ranks == 1 else
                         bands_to_contraction_slabs(
                             neighbor, band_axis=1, slab_axis=3, carrier=gc, axes=axes)[0])
                return None, _contract_band_edge(
                    bra_g, ket_g, px=px, py=py, axes=axes, nbx=nbx, nby=nby,
                    ns=ns, gs=gs, n_panels=n_panels, width=width)

            _, raw_c = jax.lax.scan(_one_dir, None, (n_ids_c, g_idx_c, g_val_c))
            return None, raw_c

        _, raw_all = jax.lax.scan(
            _one_center, None, (c_indices, neigh_idx, g_idx, g_val))
        return raw_all.reshape((-1,) + raw_all.shape[2:])

    per_rank = jax.shard_map(
        _scan_body, mesh=mesh,
        in_specs=(sphere_spec, sphere_spec, P(), P(), P(), P()),
        out_specs=P(None, "x", "y"), check_vma=False)

    @partial(jax.jit, out_shardings=out_sh)
    def _scan_overlaps(center_tile, neighbor_tile, c_indices, neigh_idx, g_idx, g_val):
        return per_rank(
            jax.lax.with_sharding_constraint(center_tile, sphere_sh),
            jax.lax.with_sharding_constraint(neighbor_tile, sphere_sh),
            c_indices, neigh_idx, g_idx, g_val)

    return _scan_overlaps


@lru_cache(maxsize=None)
def _diagonal_hamiltonian_fn(mesh, dtype):
    target_dtype = jnp.dtype(dtype)
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])

    def _diagonal_hamiltonian(e):
        nb = int(e.shape[1])
        if nb % px == 0 and nb % py == 0:
            nbx, nby = nb // px, nb // py

            def _local(e_rep):
                m_idx = jax.lax.axis_index("x") * nbx + jnp.arange(nbx, dtype=jnp.int32)
                n_idx = jax.lax.axis_index("y") * nby + jnp.arange(nby, dtype=jnp.int32)
                e_m = jnp.take(e_rep, m_idx, axis=1)
                diag = (m_idx[:, None] == n_idx[None, :])[None, :, :]
                return jnp.where(diag, e_m[:, :, None], 0.0).astype(target_dtype)

            return jax.shard_map(
                _local, mesh=mesh, in_specs=P(),
                out_specs=P(None, "x", "y"), check_vma=False)(e)
        return jax.vmap(jnp.diag)(e).astype(target_dtype)

    return jax.jit(
        _diagonal_hamiltonian,
        out_shardings=NamedSharding(mesh, P(None, "x", "y")))


@lru_cache(maxsize=None)
def _parent_edge_overlap_scan_fn(mesh, ns: int):
    """Fused direct IBZ-parent overlap scan (A5b): ZERO full-BZ WFN unfolding.

    Computes ``M_{mn}(k0, k1) = sum_G C_{s0}[c_{m,p0}(G)]^H (U_{s0}^H U_{s1})
    C_{s1}[c_{n,p1}(G')] * tau_phase(G)`` directly from band-sharded IBZ parent
    spheres ``P(None, ('x','y'), None, None)``, supporting ``ns = 1, 2, 4``.
    Returns ``(n_edges, nb_pad, nb_pad)`` at ``P(None, 'x', 'y')``.
    """
    from common.collectives import warm_mesh_cliques
    from common.contract_bands import bands_to_contraction_slabs
    from runtime.tiles import tile_units
    from symmetry_maps import apply_spinor_rotation

    warm_mesh_cliques(mesh)
    axes = ("x", "y")
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    n_ranks = px * py
    sphere_spec = band_sphere_spec()
    sphere_sh = NamedSharding(mesh, sphere_spec)
    out_sh = NamedSharding(mesh, P(None, "x", "y"))

    def _scan_body(parent_tile, p0_idx, p1_idx, trs0, trs1, w_spin, g_idx, tau_phase):
        nb_loc, ns_t, ngkmax = (int(v) for v in parent_tile.shape[1:])
        nb_pad = nb_loc * n_ranks
        nbx, nby = nb_pad // px, nb_pad // py
        gc = -(-ngkmax // n_ranks) * n_ranks
        gs = gc // n_ranks
        row_bytes = 2 * px * nb_pad * int(parent_tile.dtype.itemsize)
        fit = tile_units(row_bytes, nbx)
        n_panels = -(-nbx // fit)
        width = -(-nbx // n_panels)

        def _one_edge(_, xs):
            p0_i, p1_i, t0_i, t1_i, w_i, g_i, ph_i = xs
            c0_loc = jax.lax.dynamic_slice_in_dim(parent_tile, p0_i, 1, axis=0)
            c0_g = (c0_loc[0] if n_ranks == 1 else
                    bands_to_contraction_slabs(
                        c0_loc, band_axis=1, slab_axis=3, carrier=gc, axes=axes)[0])
            bra_g = jnp.where(t0_i, c0_g, jnp.conj(c0_g))

            c1_loc = jax.lax.dynamic_slice_in_dim(parent_tile, p1_i, 1, axis=0)
            ket = jnp.take(c1_loc, g_i, axis=-1)
            ket = jnp.where(t1_i, jnp.conj(ket), ket)
            if ns > 1:
                ket = jnp.moveaxis(
                    apply_spinor_rotation(w_i, jnp.moveaxis(ket, 2, -1)), -1, 2)
            ket = ket * ph_i[None, None, None, :]
            ket_g = (ket[0] if n_ranks == 1 else
                     bands_to_contraction_slabs(
                         ket, band_axis=1, slab_axis=3, carrier=gc, axes=axes)[0])
            return None, _contract_band_edge(
                bra_g, ket_g, px=px, py=py, axes=axes, nbx=nbx, nby=nby,
                ns=ns_t, gs=gs, n_panels=n_panels, width=width)

        _, raw_all = jax.lax.scan(
            _one_edge, None, (p0_idx, p1_idx, trs0, trs1, w_spin, g_idx, tau_phase))
        return raw_all

    per_rank = jax.shard_map(
        _scan_body, mesh=mesh,
        in_specs=(sphere_spec, P(), P(), P(), P(), P(), P(), P()),
        out_specs=P(None, "x", "y"), check_vma=False)

    @partial(jax.jit, out_shardings=out_sh)
    def _run(parent_tile, p0_idx, p1_idx, trs0, trs1, w_spin, g_idx, tau_phase):
        return per_rank(
            jax.lax.with_sharding_constraint(parent_tile, sphere_sh),
            p0_idx, p1_idx, trs0, trs1, w_spin, g_idx, tau_phase)

    return _run


@lru_cache(maxsize=None)
def _parent_stabilizer_overlap_fn(mesh, ns: int, nb: int, d_max: int):
    """Compute sparse multiplet-block stabilizer overlaps ``(n_ops, nb, d_max)`` on G-slabs.

    Zero ``O(nb^2)`` allocation: each rank holds ``(nb_pad, ns, gs)`` and reduces
    only ``(n_ops, nb, d_max)`` scalars via one ``ordered_psum``.
    """
    from common.collectives import warm_mesh_cliques
    from common.contract_bands import bands_to_contraction_slabs
    from lxkit import ordered_psum
    from symmetry_maps import apply_spinor_rotation

    warm_mesh_cliques(mesh)
    axes = ("x", "y")
    n_ranks = int(mesh.shape["x"]) * int(mesh.shape["y"])
    sphere_spec = band_sphere_spec()
    sphere_sh = NamedSharding(mesh, sphere_spec)
    out_sh = NamedSharding(mesh, P())

    def _local(parent_one, col_idx, g_idx, ph_ops, m_spin, th_bra, th_ket):
        ngkmax = int(parent_one.shape[3])
        gc = -(-ngkmax // n_ranks) * n_ranks

        def _one_op(_, xs):
            gi, ph, ms, tb, tk = xs
            bra_loc = jnp.take(parent_one, gi, axis=-1)
            bra_loc = jnp.where(tb, jnp.conj(bra_loc), bra_loc)
            ket_loc = jnp.where(tk, jnp.conj(parent_one), parent_one)
            if ns > 1:
                ket_loc = jnp.moveaxis(
                    apply_spinor_rotation(ms, jnp.moveaxis(ket_loc, 2, -1)), -1, 2)
            ket_loc = ket_loc * ph[None, None, None, :]
            bra_g = (bra_loc[0] if n_ranks == 1 else
                     bands_to_contraction_slabs(
                         bra_loc, band_axis=1, slab_axis=3, carrier=gc, axes=axes)[0])[:nb]
            ket_g = (ket_loc[0] if n_ranks == 1 else
                     bands_to_contraction_slabs(
                         ket_loc, band_axis=1, slab_axis=3, carrier=gc, axes=axes)[0])[:nb]
            # (nb, d_max): contract over spin & G-slab slot-by-slot (zero nb^2 temp).
            cols = []
            bra_c = jnp.conj(bra_g)
            for r in range(d_max):
                c_r = jnp.take(ket_g, col_idx[:, r], axis=0)
                cols.append(jnp.sum(bra_c * c_r, axis=(1, 2)))
            loc_mat = jnp.stack(cols, axis=1)
            return None, (ordered_psum(loc_mat, axes) if n_ranks > 1 else loc_mat)

        _, out = jax.lax.scan(_one_op, None, (g_idx, ph_ops, m_spin, th_bra, th_ket))
        return out

    per_rank = jax.shard_map(
        _local, mesh=mesh,
        in_specs=(sphere_spec, P(), P(), P(), P(), P(), P()),
        out_specs=P(), check_vma=False)

    @partial(jax.jit, out_shardings=out_sh)
    def _run(parent_one, col_idx, g_idx, ph_ops, m_spin, th_bra, th_ket):
        return per_rank(
            jax.lax.with_sharding_constraint(parent_one, sphere_sh),
            col_idx, g_idx, ph_ops, m_spin, th_bra, th_ket)

    return _run


@lru_cache(maxsize=None)
def _apply_sparse_sewing_sharded_fn(mesh, nb_storage: int, d_max: int):
    """Apply sparse multiplet sewing ``phase * B_L @ L @ B_R^H`` at ``P(None, None, 'x', 'y')``.

    Uses volume-preserving ``all_to_all`` (``O(nb^2 / P)`` per rank, zero
    replicated ``(nb, nb)`` matrices) inside ``lax.scan`` over ``k`` (O(1) HLO).
    """
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    nbx, nby = int(nb_storage) // px, int(nb_storage) // py
    spec = P(None, None, "x", "y")
    sharding = NamedSharding(mesh, spec)

    def _local(links_loc, phase_kd, left_id_kd, right_id_kd, col_idx_tbl, w_tbl):
        if d_max == 1:
            # Pure diagonal sewing: 100% rank-local, zero communication.
            m_idx = jax.lax.axis_index("x") * nbx + jnp.arange(nbx, dtype=jnp.int32)
            n_idx = jax.lax.axis_index("y") * nby + jnp.arange(nby, dtype=jnp.int32)
            w_diag = w_tbl[:, :, 0]                          # (n_sew+1, nb_storage)
            dl = jnp.take(jnp.take(w_diag, m_idx, axis=1), left_id_kd, axis=0)
            dr = jnp.take(jnp.take(w_diag, n_idx, axis=1), right_id_kd, axis=0)
            return (phase_kd[:, :, None, None]
                    * dl[:, :, :, None]
                    * links_loc
                    * jnp.conj(dr[:, :, None, :]))

        def _one_k(_, xs):
            l_k, ph_k, lid_k, rid_k = xs
            l_k = l_k * ph_k[:, None, None]
            # Left multiply B_L @ l_k along axis 1 (volume-preserving all_to_all).
            l_x = (l_k if px == 1 else
                   jax.lax.all_to_all(l_k, "x", split_axis=2, concat_axis=1, tiled=True))
            idx_l = col_idx_tbl[lid_k]                       # (nd, nb_storage, d_max)
            w_l = w_tbl[lid_k]                               # (nd, nb_storage, d_max)
            acc_l = jnp.zeros_like(l_x)
            for r in range(d_max):
                gathered = jnp.take_along_axis(l_x, idx_l[:, :, r:r + 1], axis=1)
                acc_l = acc_l + w_l[:, :, r:r + 1] * gathered
            l_k = (acc_l if px == 1 else
                   jax.lax.all_to_all(acc_l, "x", split_axis=1, concat_axis=2, tiled=True))

            # Right multiply l_k @ B_R^H along axis 2 (volume-preserving all_to_all).
            l_y = (l_k if py == 1 else
                   jax.lax.all_to_all(l_k, "y", split_axis=1, concat_axis=2, tiled=True))
            idx_r = col_idx_tbl[rid_k]                       # (nd, nb_storage, d_max)
            w_r = jnp.conj(w_tbl[rid_k])                     # (nd, nb_storage, d_max)
            acc_r = jnp.zeros_like(l_y)
            for r in range(d_max):
                gathered = jnp.take_along_axis(l_y, idx_r[:, None, :, r], axis=2)
                acc_r = acc_r + w_r[:, None, :, r] * gathered
            l_out = (acc_r if py == 1 else
                     jax.lax.all_to_all(acc_r, "y", split_axis=2, concat_axis=1, tiled=True))
            return None, l_out

        _, out_loc = jax.lax.scan(_one_k, None, (links_loc, phase_kd, left_id_kd, right_id_kd))
        return out_loc

    per_rank = jax.shard_map(
        _local, mesh=mesh,
        in_specs=(spec, P(), P(), P(), P(), P()),
        out_specs=spec, check_vma=False)

    @partial(jax.jit, out_shardings=sharding)
    def _run(links, phase_kd, left_id_kd, right_id_kd, col_idx_tbl, w_tbl):
        return per_rank(
            jax.lax.with_sharding_constraint(links, sharding),
            phase_kd, left_id_kd, right_id_kd, col_idx_tbl, w_tbl)

    return _run


def _pack_sparse_sewing_arrays(
    nb_storage: int,
    nb_logical: int,
    sew_diag: np.ndarray,
    sew_block_meta: np.ndarray,
    sew_block_data: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Pack sparse multiplet sewing records into ``(col_idx, W, d_max)`` with slot 0 = identity."""
    n_sew = int(sew_diag.shape[0])
    nb_s = int(nb_storage)
    nb_l = int(nb_logical)
    if sew_block_meta.size == 0:
        d_max = 1
    else:
        d_max = int(np.max(sew_block_meta[:, 2] - sew_block_meta[:, 1]))
    col_idx = np.zeros((n_sew + 1, nb_s, d_max), dtype=np.int32)
    w_tbl = np.zeros((n_sew + 1, nb_s, d_max), dtype=np.complex128)
    arange_nb = np.arange(nb_s, dtype=np.int32)
    # Slot 0 is identity; all other slots default to identity on pad bands [nb_l, nb_s).
    col_idx[:, :, 0] = arange_nb[None, :]
    w_tbl[:, :, 0] = 1.0
    if n_sew > 0:
        w_tbl[1:, :nb_l, 0] = sew_diag
    off = 0
    for u_idx, lo, hi in sew_block_meta:
        u = int(u_idx) + 1
        lo_i, hi_i = int(lo), int(hi)
        d = hi_i - lo_i
        blk = sew_block_data[off:off + d * d].reshape(d, d)
        off += d * d
        col_idx[u, lo_i:hi_i, :d] = np.arange(lo_i, hi_i, dtype=np.int32)[None, :]
        w_tbl[u, lo_i:hi_i, :d] = blk
    return col_idx, w_tbl, d_max


def _energy_multiplet_slices_1d(energies_1d: np.ndarray, deg_tol: float = 1.0e-4):
    """Contiguous energy multiplet slices ``[(lo, hi), ...]`` for one k-point."""
    e = np.asarray(energies_1d, dtype=np.float64).reshape(-1)
    nb = int(e.size)
    if nb == 0:
        return ()
    out = []
    lo = 0
    for b in range(1, nb):
        if abs(float(e[b]) - float(e[b - 1])) > deg_tol:
            out.append((lo, b))
            lo = b
    out.append((lo, nb))
    return tuple(out)


def _nbands_cuts_stabilizer_multiplet(wfn, sym, nbands: int | None,
                                      deg_tol: float = 1.0e-4) -> bool:
    """True when ``[0, nbands)`` splits a degenerate multiplet at a stabilizer IBZ k-point."""
    if nbands is None or wfn is None:
        return False
    nb = int(nbands)
    energies = np.asarray(wfn.energies, dtype=np.float64)
    if energies.ndim == 3:
        energies = energies[0]
    if energies.ndim != 2 or nb <= 0 or nb >= int(energies.shape[1]):
        return False
    irr = np.asarray(sym.irr_idx_k, dtype=np.int64)
    counts = np.bincount(irr, minlength=int(energies.shape[0]))
    active = np.asarray(
        getattr(sym, "active_symmetry_rows",
                np.arange(np.asarray(sym.sym_mats_k).shape[0], dtype=np.int32)),
        dtype=np.int32)
    n_act = int(active.size)
    for p in range(int(energies.shape[0])):
        if 0 < int(counts[p]) < n_act:
            if abs(float(energies[p, nb]) - float(energies[p, nb - 1])) <= deg_tol:
                return True
    return False


def _multiplet_clean_nbands_below(wfn, sym, nb: int,
                                  deg_tol: float = 1.0e-4) -> int:
    """Largest band count ``<= nb`` dropping any truncated top stabilizer multiplet."""
    nb = int(nb)
    energies = np.asarray(getattr(wfn, "energies", ()), dtype=np.float64)
    if energies.ndim == 3:
        energies = energies[0]
    if energies.ndim != 2 or nb <= 1 or energies.shape[1] < nb:
        return max(0, nb - 1)
    irr = np.asarray(sym.irr_idx_k, dtype=np.int64)
    counts = np.bincount(irr, minlength=int(energies.shape[0]))
    active = np.asarray(
        getattr(sym, "active_symmetry_rows",
                np.arange(np.asarray(sym.sym_mats_k).shape[0], dtype=np.int32)),
        dtype=np.int32)
    n_act = int(active.size)
    stab_p = [p for p in range(int(energies.shape[0])) if 0 < int(counts[p]) < n_act]
    if not stab_p:
        return max(0, nb - 1)
    cand = min(
        int(_energy_multiplet_slices_1d(energies[p, :nb], deg_tol=deg_tol)[-1][0])
        for p in stab_p
    )
    while cand > 0 and _nbands_cuts_stabilizer_multiplet(wfn, sym, cand, deg_tol=deg_tol):
        cand = min(
            int(_energy_multiplet_slices_1d(energies[p, :cand], deg_tol=deg_tol)[-1][0])
            if abs(float(energies[p, cand]) - float(energies[p, cand - 1])) <= deg_tol
            else cand
            for p in stab_p
        )
    return int(cand)


def _minimal_edge_orbit_table(sym, wfn, source_steps):
    """Build the minimal directed-edge orbit table under ``sym.active_symmetry_rows``."""
    from symmetry_maps import directed_edge_orbit_table

    active = np.asarray(
        getattr(sym, "active_symmetry_rows",
                np.arange(np.asarray(sym.sym_mats_k).shape[0], dtype=np.int32)),
        dtype=np.int32)
    return directed_edge_orbit_table(
        kgrid=np.asarray(wfn.kgrid, dtype=np.int32),
        kgrid_shift=np.asarray(wfn.shift, dtype=np.float64),
        sym_mats_k=np.asarray(sym.sym_mats_k, dtype=np.int32),
        source_full_ids=np.asarray(sym.kirr_fullids, dtype=np.int32),
        source_steps=np.asarray(source_steps, dtype=np.int32),
        target_steps=np.asarray(source_steps, dtype=np.int32),
        n_sym_spatial=int(np.asarray(sym.sym_matrices).shape[0]),
        active_symmetry_rows=active,
        minimal_orbits=True,
    )


def _resolve_pt_bispinor_lift(
    bispinor: bool,
    bispinor_lift: str | None,
) -> str | None:
    """Resolve the canonical current bispinor lift when ``bispinor=True``."""
    if not bool(bispinor):
        return None
    if bispinor_lift is not None:
        return bispinor_lift
    from common.four_current_model import resolve_four_current_representation
    return resolve_four_current_representation(True, None).current_lift


def _compute_minimal_edge_sewing_tables(
    *,
    wfn,
    sym,
    mesh,
    table: dict,
    orb_wraps: np.ndarray,
    nb: int,
    bispinor: bool = False,
    bispinor_lift: str | None = None,
    parent_tile=None,
    parent_pos_map: dict | None = None,
) -> dict[str, np.ndarray]:
    """Compute exact compact endpoint sewing tables for minimal-orbit link unfolding.

    Handles both scalar spinor/non-symmorphic phases (folded directly into
    ``edge_phase`` with zero sewing overhead) and non-trivial stabilizer blocks
    at high-symmetry k-points (computed from IBZ parent spheres on G-slabs with
    zero full-BZ WFN unfolding and zero ``O(nb^2)`` replication).
    """
    from common.collectives import device_put_process_local
    from wfn_loader import IBZRows

    nk = int(sym.nk_tot)
    nd = int(table["target_steps"].shape[0])
    irr = np.asarray(sym.irr_idx_k, dtype=np.int32)
    sidx = np.asarray(sym.sym_idx_k, dtype=np.int32)
    nss = int(np.asarray(sym.sym_matrices).shape[0])
    Smk = np.asarray(sym.sym_mats_k, dtype=np.int64)
    tnp = np.asarray(sym.translations, dtype=np.float64)
    kpts = np.asarray(sym.unfolded_kpts, dtype=np.float64)
    eff_lift = _resolve_pt_bispinor_lift(bispinor, bispinor_lift)
    ns = 4 if bispinor else int(wfn.nspinor)
    U_all = np.asarray(
        sym.spinor_action(np.arange(2 * nss, dtype=np.int32), nspinor=ns),
        dtype=np.complex128)
    Smk_inv = np.rint(np.linalg.inv(Smk)).astype(np.int64)
    Gu_all = np.empty((nk, 3), dtype=np.int64)
    for k in range(nk):
        s_k = int(sidx[k])
        Gu_all[k] = sym.get_umklapp_vector(wfn, k, s_k, int(irr[k]), Smk[s_k])

    energies_ibz = np.asarray(wfn.energies, dtype=np.float64)
    if energies_ibz.ndim == 3:
        energies_ibz = energies_ibz[0]
    eye3 = np.eye(3, dtype=np.int64)

    orbit_idx = np.asarray(table["orbit_idx"], dtype=np.int32)
    sym_kd = np.asarray(table["sym_idx"], dtype=np.int32)
    rev_kd = np.asarray(table["reverse"], dtype=bool)
    st0_kd = np.asarray(table["stored_start_full"], dtype=np.int32)
    st1_kd = np.asarray(table["stored_end_full"], dtype=np.int32)
    tgt0_kd = np.asarray(table["target_start_full"], dtype=np.int32)
    tgt1_kd = np.asarray(table["target_end_full"], dtype=np.int32)

    # Collect all unique (k_src, g_op, k_dst) endpoint triples.
    scalar_phase: dict[tuple[int, int, int], complex] = {}
    stab_by_parent: dict[int, list[tuple[int, int, int]]] = {}
    stab_key_to_id: dict[tuple[int, int, int], int] = {}

    def _register_endpoint(k_src: int, g_op: int, k_dst: int):
        key = (k_src, g_op, k_dst)
        if key in scalar_phase or key in stab_key_to_id:
            return
        p = int(irr[k_src])
        h0, h1 = int(sidx[k_src]), int(sidx[k_dst])
        Sg, Sh0, Sh1 = Smk[g_op], Smk[h0], Smk[h1]
        S_stab = Smk_inv[h1] @ Sg @ Sh0
        th_g, th_0, th_1 = (g_op >= nss), (h0 >= nss), (h1 >= nss)
        th_stab = (th_1 != (th_g != th_0))
        U_h0_g = np.conj(U_all[h0]) if th_g else U_all[h0]
        M_spin = U_all[h1].conj().T @ U_all[g_op] @ U_h0_g
        tg = tnp[g_op % nss]
        if np.array_equal(S_stab, eye3) and not th_stab:
            spin_sig = complex(M_spin[0, 0])
            alpha = spin_sig * np.exp(1j * float((Sg @ Gu_all[k_src]) @ tg))
            scalar_phase[key] = alpha
        else:
            stab_key_to_id[key] = len(stab_key_to_id)
            stab_by_parent.setdefault(p, []).append(key)

    for k in range(nk):
        for d in range(nd):
            g_op = int(sym_kd[k, d])
            if bool(rev_kd[k, d]):
                # Reversed: left target endpoint is g(st1) == tgt0, right is g(st0) == tgt1.
                _register_endpoint(int(st1_kd[k, d]), g_op, int(tgt0_kd[k, d]))
                _register_endpoint(int(st0_kd[k, d]), g_op, int(tgt1_kd[k, d]))
            else:
                _register_endpoint(int(st0_kd[k, d]), g_op, int(tgt0_kd[k, d]))
                _register_endpoint(int(st1_kd[k, d]), g_op, int(tgt1_kd[k, d]))

    n_sew = len(stab_key_to_id)
    sew_diag = np.ones((n_sew, nb), dtype=np.complex128)
    block_meta_list: list[tuple[int, int, int]] = []
    block_data_list: list[np.ndarray] = []

    if n_sew > 0:
        ngkmax = int(wfn.ngkmax)
        rep_sh = NamedSharding(mesh, P())
        row_fn = _sphere_row_kernel(mesh)
        id_tol = 1.0e-13
        for p, keys in stab_by_parent.items():
            slices = _energy_multiplet_slices_1d(energies_ibz[p, :nb], deg_tol=1.0e-4)
            d_max_p = max((hi - lo for lo, hi in slices), default=1)
            col_idx_p = np.zeros((nb, d_max_p), dtype=np.int32)
            for lo, hi in slices:
                d_b = hi - lo
                col_idx_p[lo:hi, :d_b] = np.arange(lo, hi, dtype=np.int32)[None, :]
            g_p = np.asarray(wfn.gvecs(k=IBZRows((p,)))[0], dtype=np.int32)
            ngp = int(wfn.ngk_valid(k=IBZRows((p,)))[0])
            gidx_p = build_g_table_index(g_p, ngp)
            Gp = g_p[:ngp].astype(np.int64)

            n_ops = len(keys)
            g_idx_ops = np.zeros((n_ops, ngkmax), dtype=np.int32)
            ph_ops = np.zeros((n_ops, ngkmax), dtype=np.complex128)
            m_spin_ops = np.empty((n_ops, ns, ns), dtype=np.complex128)
            th_bra_ops = np.empty((n_ops,), dtype=bool)
            th_ket_ops = np.empty((n_ops,), dtype=bool)
            for oi, (k_src, g_op, k_dst) in enumerate(keys):
                h0, h1 = int(sidx[k_src]), int(sidx[k_dst])
                Sg, Sh0, Sh1 = Smk[g_op], Smk[h0], Smk[h1]
                th_g, th_0, th_1 = (g_op >= nss), (h0 >= nss), (h1 >= nss)
                U_h0_g = np.conj(U_all[h0]) if th_g else U_all[h0]
                m_spin_ops[oi] = U_all[h1].conj().T @ U_all[g_op] @ U_h0_g
                th_bra_ops[oi] = th_1
                th_ket_ops[oi] = (th_g != th_0)
                Gu_gk = np.rint(kpts[k_dst] - Sg @ kpts[k_src]).astype(np.int64)
                Gk = Gp @ Sh0.T - Gu_all[k_src][None, :]
                Ggk = Gk @ Sg.T - Gu_gk[None, :]
                Gp_dst = (Ggk + Gu_all[k_dst][None, :]) @ Smk_inv[h1].T
                g_pad = np.zeros_like(g_p)
                g_pad[:ngp] = Gp_dst
                gi, gv = lookup_g_wrap_indexed(
                    gidx_p, g_pad, np.zeros(3, dtype=np.int32), ngk_center=ngp)
                g_idx_ops[oi] = gi
                tg, t0, t1 = tnp[g_op % nss], tnp[h0 % nss], tnp[h1 % nss]
                arg = ((Gp_dst @ Sh1.T) @ t1
                       - (Gk @ Sg.T) @ tg
                       - (-1.0 if th_g else 1.0) * ((Gp @ Sh0.T) @ t0))
                ph_ops[oi, :ngp] = np.where(gv[:ngp], np.exp(1j * arg), 0.0)

            if parent_tile is not None and parent_pos_map is not None and p in parent_pos_map:
                parent_one = (parent_tile if int(parent_tile.shape[0]) == 1
                              else row_fn(parent_tile, np.int32(parent_pos_map[p])))
            else:
                parent_one = wfn.load(
                    bands=(0, nb), k=IBZRows((p,)),
                    sharding=band_sphere_spec(), bispinor=bool(bispinor),
                    bispinor_lift=eff_lift)
            raw_blocks = np.asarray(jax.device_get(
                _parent_stabilizer_overlap_fn(mesh, ns, nb, d_max_p)(
                    parent_one,
                    device_put_process_local(col_idx_p, rep_sh),
                    device_put_process_local(g_idx_ops, rep_sh),
                    device_put_process_local(ph_ops, rep_sh),
                    device_put_process_local(m_spin_ops, rep_sh),
                    device_put_process_local(th_bra_ops, rep_sh),
                    device_put_process_local(th_ket_ops, rep_sh),
                )))
            del parent_one

            for oi, key in enumerate(keys):
                u = stab_key_to_id[key]
                mat_sp = raw_blocks[oi]
                for lo, hi in slices:
                    d_b = hi - lo
                    blk = mat_sp[lo:hi, :d_b]
                    if d_b == 1:
                        val = complex(blk[0, 0])
                        nrm = abs(val)
                        if nrm < 0.99:
                            return None
                        sew_diag[u, lo] = val / nrm
                    else:
                        u_svd, s_svd, vh_svd = np.linalg.svd(blk, full_matrices=False)
                        if float(np.min(s_svd)) < 0.99:
                            return None
                        u_blk = u_svd @ vh_svd
                        if float(np.max(np.abs(u_blk - np.eye(d_b)))) > id_tol:
                            block_meta_list.append((u, lo, hi))
                            block_data_list.append(u_blk.reshape(-1))

    edge_phase = np.empty((nk, nd), dtype=np.complex128)
    sew_left_id = np.full((nk, nd), -1, dtype=np.int32)
    sew_right_id = np.full((nk, nd), -1, dtype=np.int32)
    for k in range(nk):
        for d in range(nd):
            o = int(orbit_idx[k, d])
            g_op = int(sym_kd[k, d])
            rev = bool(rev_kd[k, d])
            sign = 1.0 if rev else -1.0
            ph = np.exp(1j * sign * float((Smk[g_op] @ orb_wraps[o]) @ tnp[g_op % nss]))
            if rev:
                k_l = (int(st1_kd[k, d]), g_op, int(tgt0_kd[k, d]))
                k_r = (int(st0_kd[k, d]), g_op, int(tgt1_kd[k, d]))
            else:
                k_l = (int(st0_kd[k, d]), g_op, int(tgt0_kd[k, d]))
                k_r = (int(st1_kd[k, d]), g_op, int(tgt1_kd[k, d]))
            if k_l in scalar_phase:
                ph *= scalar_phase[k_l]
            else:
                sew_left_id[k, d] = stab_key_to_id[k_l]
            if k_r in scalar_phase:
                ph *= np.conj(scalar_phase[k_r])
            else:
                sew_right_id[k, d] = stab_key_to_id[k_r]
            edge_phase[k, d] = ph

    sew_block_meta = (np.asarray(block_meta_list, dtype=np.int32).reshape(-1, 3)
                      if block_meta_list else np.zeros((0, 3), dtype=np.int32))
    sew_block_data = (np.concatenate(block_data_list, axis=0).astype(np.complex128)
                      if block_data_list else np.zeros((0,), dtype=np.complex128))
    return {
        "edge_phase": edge_phase,
        "sew_left_id": sew_left_id,
        "sew_right_id": sew_right_id,
        "sew_count": np.int32(n_sew),
        "sew_diag": sew_diag,
        "sew_block_meta": sew_block_meta,
        "sew_block_data": sew_block_data,
    }


def _unfold_minimal_orbit_links(
    stored_links,
    *,
    mesh,
    nb_logical: int,
    orbit_idx: np.ndarray,
    reverse: np.ndarray,
    antiunitary: np.ndarray,
    sewing: dict[str, np.ndarray],
):
    """Unfold ``(n_orbits, 1, nb_s, nb_s)`` minimal-orbit links to ``(nk, nd, nb_s, nb_s)``."""
    from common.collectives import device_put_process_local

    nb_storage = int(stored_links.shape[-1])
    rep_sh = NamedSharding(mesh, P())
    selected = stored_links[np.asarray(orbit_idx, dtype=np.int32), 0]
    rev_arr = np.asarray(reverse, dtype=bool)
    anti_arr = np.asarray(antiunitary, dtype=bool)
    if np.any(rev_arr):
        dag_sel = _sharded_dagger(selected, mesh)
        rev_dev = device_put_process_local(rev_arr[:, :, None, None], rep_sh)
        unfolded = jnp.where(rev_dev, dag_sel, selected)
    else:
        unfolded = selected
    if np.any(anti_arr):
        anti_dev = device_put_process_local(anti_arr[:, :, None, None], rep_sh)
        unfolded = jnp.where(anti_dev, jnp.conj(unfolded), unfolded)

    col_idx, w_tbl, d_max = _pack_sparse_sewing_arrays(
        nb_storage, int(nb_logical),
        sewing["sew_diag"], sewing["sew_block_meta"], sewing["sew_block_data"])
    left_id = np.asarray(sewing["sew_left_id"], dtype=np.int32) + 1
    right_id = np.asarray(sewing["sew_right_id"], dtype=np.int32) + 1
    return _apply_sparse_sewing_sharded_fn(mesh, nb_storage, d_max)(
        unfolded,
        device_put_process_local(
            np.asarray(sewing["edge_phase"], dtype=np.complex128), rep_sh),
        device_put_process_local(left_id, rep_sh),
        device_put_process_local(right_id, rep_sh),
        device_put_process_local(col_idx, rep_sh),
        device_put_process_local(w_tbl, rep_sh),
    )


def wfn_link_stencil(wfn):
    """:func:`common.parallel_transport.link_stencil` on this WFN's mesh."""
    return link_stencil(
        tuple(int(n) for n in np.asarray(wfn.kgrid).reshape(3)),
        np.asarray(wfn.bvec, dtype=np.float64) * float(wfn.blat))


def link_symmetry_reduction_applies(sym, kgrid, *, wfn=None, nbands=None) -> bool:
    """Whether minimal directed-edge orbit reduction is DEFINED here (A5a).

    Uses ``symmetry_maps.directed_edge_orbit_table(..., minimal_orbits=True)``
    to partition all full-BZ directed links into disjoint ``G_active x {fwd, rev}``
    orbits for arbitrary Marzari-Vanderbilt shells (bcc, fcc, hexagonal, simple
    cubic, 2D slabs, shifted grids) including TRS-reversed edges.  Falls back to
    False only when ``sym.parent_k_domain == "full_bz"``, the grid has no link
    stencil, the requested band manifold splits a degenerate multiplet at a
    stabilizer k-point, or the point group fails to permute the mesh/stencil.
    """
    if getattr(sym, "parent_k_domain", "ibz") == "full_bz":
        return False
    mats_all = np.asarray(sym.sym_mats_k, dtype=np.float64)
    active = np.asarray(
        getattr(sym, "active_symmetry_rows",
                np.arange(mats_all.shape[0], dtype=np.int32)),
        dtype=np.int32)
    mats = mats_all[active]
    if mats.ndim != 3 or mats.shape[-2:] != (3, 3):
        raise ValueError(
            f"sym_mats_k must be (n_sym, 3, 3); got {mats.shape}")
    if wfn is not None:
        if undersampled_link_axes(kgrid):
            return False
        source_steps = wfn_link_stencil(wfn).steps
        if source_steps.shape[0] == 0:
            return False
        if _nbands_cuts_stabilizer_multiplet(wfn, sym, nbands):
            return False
        try:
            table = _minimal_edge_orbit_table(sym, wfn, source_steps)
        except ValueError:
            return False
        return int(table["n_orbits"]) < int(sym.nk_tot) * int(source_steps.shape[0])

    grid = np.asarray(kgrid, dtype=np.float64).reshape(3)
    steps = np.eye(3, dtype=np.int64)
    allowed = {tuple(int(x) for x in row)
               for row in np.concatenate([steps, -steps], axis=0)}
    for mat in mats:
        for step in steps:
            raw = (mat @ (step / grid)) * grid
            rounded = np.rint(raw)
            if float(np.max(np.abs(raw - rounded))) > 1.0e-10:
                return False
            if tuple(int(x) for x in rounded) not in allowed:
                return False
    return True


__all__ = [
    "collapsed_axis_position_operators",
    "collapsed_axis_position_operators_ibz",
    "complete_parallel_transport",
    "pt_collapsed_position_rot_tables",
    "publish_dft_velocity",
    "CONNECTION_CART_DATASET",
    "CONNECTION_REDUCED_DATASET",
    "ENERGIES_DATASET",
    "LINKS_DATASET",
    "OCCUPATIONS_DATASET",
    "SCHEMA_VERSION",
    "SINGULAR_VALUES_DATASET",
    "VELOCITY_DFT_DATASET",
    "complete_velocity_validation",
    "link_symmetry_reduction_applies",
    "stored_link_steps",
    "wfn_link_stencil",
    "hermitianize_band_face",
    "initialize_parallel_transport_artifact",
    "load_full_bz_links",
    "load_link_singular_values",
    "load_parallel_transport_tensor",
    "validate_parallel_transport_artifact",
    "write_parallel_transport_artifact",
    "write_velocity_validation",
]


def _require_service_apis():
    """Import sibling-lane service APIs only when the opt-in path runs."""
    try:
        from distrib_la import plan_polar_factor
    except (ImportError, AttributeError) as exc:
        raise RuntimeError(
            "parallel-transport preprocessing requires the public service "
            "distrib_la.plan_polar_factor(mesh, n=..., "
            "backend=..., rcond=...); merge the distrib_la "
            "polar-factor service lane"
        ) from exc
    try:
        from symmetry_maps import (apply_band_matrix_symmetry,
                                   directed_edge_orbit_table)
    except (ImportError, AttributeError) as exc:
        raise RuntimeError(
            "parallel-transport preprocessing requires the public symmetry "
            "service APIs for directed edges and band-matrix "
            "actions; merge the symmetry service lane"
        ) from exc
    return (plan_polar_factor, directed_edge_orbit_table,
            apply_band_matrix_symmetry)


def _full_band_tables(wfn, sym, nbands: int) -> tuple[np.ndarray, np.ndarray]:
    """Return spin-channel-zero DFT energies/occupations on the full grid."""
    irr = np.asarray(sym.irr_idx_k, dtype=np.int32)
    energies = np.asarray(wfn.energies)
    occupations = np.asarray(wfn.occs)
    if energies.ndim == 3:
        energies = energies[0]
    if occupations.ndim == 3:
        occupations = occupations[0]
    if energies.ndim != 2 or occupations.ndim != 2:
        raise ValueError(
            "WFN energies and occupations must reduce to (nk_ibz, nb); "
            f"got {energies.shape} and {occupations.shape}")
    nb = int(nbands)
    return (np.asarray(energies[irr, :nb], dtype=np.float64),
            np.asarray(occupations[irr, :nb], dtype=np.float64))


def initialize_parallel_transport_artifact(
    path: str | Path,
    *,
    wfn,
    sym,
    mesh,
    nbands: int,
    effective_nspinor: int,
    bispinor: bool,
    velocity_dft_kmajor,
    wfn_path: str,
    wfn_fingerprint: str,
    vnl_included: bool,
    rcond: float = 1.0e-10,
    hubbard_provenance: str | None = None,
    collapsed_position_kmajor=None,
    collapsed_axis_centers=None,
    velocity_kinetic_kmajor=None,
    return_position_dir_major: bool = False,
    io=None,
    group: str = "",
    write_berry_connection: bool = False,
    velocity_dft_from_dipole: bool = False,
    pt_star=None,
    rot_pos_k=None,
):
    """Create the schema and write exact velocity before the WFN stream.

    ``vnl_included`` is the operator provenance of the stored velocity
    ``v = p + i[V_NL, r]``: whether V_NL is in it at all.  It is REQUIRED and
    written as the scalar dataset ``vnl_included`` (i32), the same fact
    ``dipole.h5`` stamps as ``prov_skip_vnl``.

    ``collapsed_position_kmajor`` ``(nk_store, 3, nb_pad, nb_pad)`` is the
    position operator ``Z_a`` of every collapsed axis (zero elsewhere), the
    connection those axes use instead of a link stencil
    (``common.parallel_transport.link_stencil_orders``); it is REQUIRED when
    the k grid has a collapsed axis and refused when it has none.
    ``collapsed_axis_centers`` are the three slab/wire centre fractional
    coordinates (NaN on stencil axes), stamped for provenance.

    When ``pt_star`` (:class:`file_io.dipole.DipoleStarTables`) is supplied,
    vector datasets (``velocity_dft_cart``, ``velocity_kinetic_cart``, and
    ``collapsed_position_reduced``) are stored on the symmetry-reduced IBZ star
    wedge (``nrk``) with self-contained unfolding tables, shrinking disk usage
    by ``~N_sym``.  When ``velocity_dft_from_dipole=True`` (inside
    ``onebody.h5`` alongside ``/dipole`` covering ``[0, nbands)``),
    ``velocity_dft_cart`` is not duplicated on disk and readers transparently
    unfold ``/dipole/dipole_cart``.  Unused full-BZ ``berry_connection_*``
    datasets are omitted unless ``write_berry_connection=True``.
    """
    nb = int(nbands)
    kgrid = tuple(int(n) for n in np.asarray(wfn.kgrid).reshape(3))
    reduced = link_symmetry_reduction_applies(sym, kgrid, wfn=wfn, nbands=nb)
    nk = int(sym.nk_tot)
    ibz_store = pt_star is not None
    nk_store = int(pt_star.nk_ibz) if ibz_store else nk
    stencil = (None if undersampled_link_axes(kgrid)
               else wfn_link_stencil(wfn))
    energies, occupations = _full_band_tables(wfn, sym, nb)
    delegate_vel = bool(velocity_dft_from_dipole)
    velocity = None
    if not delegate_vel:
        if velocity_dft_kmajor is None:
            raise ValueError(
                "velocity_dft_kmajor is required unless velocity_dft_from_dipole=True"
            )
        velocity = jnp.asarray(velocity_dft_kmajor)
        if velocity.ndim != 4 or velocity.shape[:2] != (nk_store, 3):
            raise ValueError(
                f"velocity_dft_kmajor must be (nk={nk_store}, 3, nb_pad, nb_pad); "
                f"got {tuple(velocity.shape)}")
        if velocity.shape[-2] != velocity.shape[-1] or velocity.shape[-1] < nb:
            raise ValueError(
                f"velocity band shape {tuple(velocity.shape[-2:])} does not "
                f"contain logical nbands={nb}")
    orders = (None if undersampled_link_axes(kgrid)
              else link_stencil_orders(kgrid))
    collapsed = collapsed_axes(kgrid)
    if collapsed and collapsed_position_kmajor is None:
        raise ValueError(
            "GATE pt_collapsed_axis_needs_position: kgrid "
            f"{kgrid} has collapsed axis/axes {collapsed} and the artifact "
            "needs their real-space position operator (the producer's "
            "collapsed-axis sweep); none was supplied.")
    if not collapsed and collapsed_position_kmajor is not None:
        raise ValueError(
            f"kgrid {kgrid} has no collapsed axis; a collapsed position "
            "operator was supplied anyway")
    position = None
    pos_ibz = False
    if collapsed:
        position = jnp.asarray(collapsed_position_kmajor)
        if ibz_store and int(position.shape[0]) == nk_store and rot_pos_k is not None:
            pos_ibz = True
        elif int(position.shape[0]) != nk:
            raise ValueError(
                "collapsed_position_kmajor leading k extent must match "
                f"{nk_store if (ibz_store and rot_pos_k is not None) else nk}; "
                f"got {tuple(position.shape)}")
        if position.ndim != 4 or int(position.shape[1]) != 3 or int(position.shape[-1]) < nb:
            raise ValueError(
                f"collapsed_position_kmajor shape {tuple(position.shape)} invalid for nbands={nb}")
    centers = np.full(3, np.nan, dtype=np.float64)
    if collapsed_axis_centers is not None:
        centers = np.asarray(collapsed_axis_centers, dtype=np.float64)
        if centers.shape != (3,):
            raise ValueError(
                f"collapsed_axis_centers must be three values; got "
                f"{centers.shape}")

    reciprocal = np.asarray(wfn.bvec, dtype=np.float64) * float(wfn.blat)

    vel_k_store = (
        jnp.asarray(velocity_kinetic_kmajor)
        if velocity_kinetic_kmajor is not None else None
    )
    if vel_k_store is not None and vel_k_store.shape[:2] != (nk_store, 3):
        raise ValueError(
            f"velocity_kinetic_kmajor must be ({nk_store}, 3, nb_pad, nb_pad); "
            f"got {tuple(vel_k_store.shape)}")

    pos_nk_store = nk_store if pos_ibz else nk
    expected_bytes = (
        (3 * nk_store * nb * nb * 16 if not delegate_vel else 0)
        + (3 * nk_store * nb * nb * 16 if vel_k_store is not None else 0)
        + (3 * pos_nk_store * nb * nb * 16 if position is not None else 0)
        + (2 * 3 * nk * nb * nb * 16 if write_berry_connection else 0)
    )
    k_storage_label = "ibz" if ibz_store else "full_bz"
    grp = str(group or "").strip("/")
    if io is not None:
        io_cm = nullcontext(io.scoped(grp) if grp else io)
    else:
        open_mode = "a" if grp else "w"
        io_cm = SlabIO(
            str(path), mode=open_mode, mesh=mesh,
            expected_bytes=(None if open_mode == "a" else expected_bytes),
            group=grp,
        )
    with io_cm as active_io:
        if not delegate_vel:
            active_io.create_dataset(
                VELOCITY_DFT_DATASET, shape=(3, nk_store, nb, nb),
                dtype=np.complex128,
                attrs={
                    "k_storage": k_storage_label,
                    "components": "Cartesian",
                    "band_layout": "P(None,None,x,y)",
                    "units": "WFN velocity convention",
                    "manifold": "bands [band_start, band_stop)",
                })
        if vel_k_store is not None:
            active_io.create_dataset(
                VELOCITY_KINETIC_DATASET, shape=(3, nk_store, nb, nb),
                dtype=np.complex128,
                attrs={
                    "k_storage": k_storage_label,
                    "components": "Cartesian",
                    "band_layout": "P(None,None,x,y)",
                    "units": "WFN velocity convention",
                    "operator": "p alone (no V_NL, no V_U)",
                })
        if position is not None:
            active_io.create_dataset(
                COLLAPSED_POSITION_DATASET, shape=(3, pos_nk_store, nb, nb),
                dtype=np.complex128,
                attrs={
                    "k_storage": ("ibz" if pos_ibz else "full_bz"),
                    "components": ("reduced reciprocal coordinates: "
                                   "Z_a = <m| b_a . r |n> = 2 pi <m| f_a |n>"),
                    "band_layout": "P(None,None,x,y)",
                    "hermitian": True,
                    "nonzero_axes": "collapsed (one-point) axes only",
                    "branch_cut": ("centre of the largest vacuum gap "
                                   "(collapsed_axis_vacuum_gap)"),
                })
        if write_berry_connection:
            active_io.create_dataset(
                CONNECTION_REDUCED_DATASET, shape=(3, nk, nb, nb),
                dtype=np.complex128,
                attrs={
                    "k_storage": "full_bz",
                    "components": "reduced reciprocal coordinates",
                    "band_layout": "P(None,None,x,y)",
                    "hermitian": True,
                    "finite_difference_order": (
                        "per link_stencil shell: 4 (>=5 points per line), 2 "
                        "(3-4); position operator on a collapsed axis"),
                })
            active_io.create_dataset(
                CONNECTION_CART_DATASET, shape=(3, nk, nb, nb),
                dtype=np.complex128,
                attrs={
                    "k_storage": "full_bz",
                    "components": "Cartesian",
                    "band_layout": "P(None,None,x,y)",
                    "hermitian": True,
                    "conversion": "A_cart = B^{-T} A_reduced",
                })
        move_k_dir = _moveaxis_k_dir_fn(mesh)
        if not delegate_vel:
            active_io.write_slab(VELOCITY_DFT_DATASET, move_k_dir(velocity))
        if vel_k_store is not None:
            active_io.write_slab(
                VELOCITY_KINETIC_DATASET, move_k_dir(vel_k_store))
        position_dir_major = None
        if position is not None:
            position_dir_stored = move_k_dir(position)
            active_io.write_slab(COLLAPSED_POSITION_DATASET, position_dir_stored)
            if return_position_dir_major:
                if pos_ibz:
                    from .dipole import unfold_dipole_polar_sharded
                    position_dir_major = unfold_dipole_polar_sharded(
                        position_dir_stored,
                        irr_idx=pt_star.irr_idx_k,
                        is_anti=pt_star.is_anti_k,
                        rot_cart=rot_pos_k,
                        mesh=mesh,
                    )
                else:
                    position_dir_major = position_dir_stored
        active_io.write_attr(
            "velocity_dft_from_dipole", np.int32(1 if delegate_vel else 0),
        )
        active_io.write_attr(
            "pt_k_storage_ibz", np.int32(1 if ibz_store else 0),
        )
        active_io.write_attr(
            "pt_pos_k_storage_ibz",
            np.int32(1 if (pos_ibz and rot_pos_k is not None) else 0),
        )
        if ibz_store:
            active_io.write_attr("pt_nrk", np.int32(nk_store))
            active_io.write_attr(
                "pt_star_irr_idx_k",
                np.ascontiguousarray(pt_star.irr_idx_k, dtype=np.int32),
            )
            active_io.write_attr(
                "pt_star_is_anti_k",
                np.ascontiguousarray(pt_star.is_anti_k, dtype=np.int32),
            )
            active_io.write_attr(
                "pt_star_rot_cart_k",
                np.ascontiguousarray(pt_star.rot_cart_k, dtype=np.float64),
            )
        if pos_ibz and rot_pos_k is not None:
            active_io.write_attr(
                "pt_star_rot_pos_k",
                np.ascontiguousarray(rot_pos_k, dtype=np.float64),
            )
        if orders is not None:
            active_io.write_attr("link_stencil_orders",
                                 np.asarray(orders, dtype=np.int32))
        if stencil is not None:
            active_io.write_attr("link_stencil_step_orders",
                                 np.asarray(stencil.orders, dtype=np.int32))
            active_io.write_attr("link_stencil_coefficients", stencil.coefficients)
        active_io.write_attr("collapsed_axis_flags",
                             np.asarray([int(n == 1) for n in kgrid],
                                        dtype=np.int32))
        active_io.write_attr("collapsed_axis_center_frac", centers)
        active_io.write_attr(ENERGIES_DATASET, energies)
        active_io.write_attr(OCCUPATIONS_DATASET, occupations)
        active_io.write_attr("schema_version", np.int32(SCHEMA_VERSION))
        active_io.write_attr("band_start", np.int32(0))
        active_io.write_attr("band_stop", np.int32(nb))
        active_io.write_attr("spin_channel", np.int32(0))
        active_io.write_attr("effective_nspinor", np.int32(effective_nspinor))
        active_io.write_attr("bispinor", np.int32(bool(bispinor)))
        active_io.write_attr("vnl_included", np.int32(bool(vnl_included)))
        active_io.write_attr("kgrid", np.asarray(wfn.kgrid, dtype=np.int32))
        active_io.write_attr("kgrid_shift", np.asarray(wfn.shift, dtype=np.float64))
        active_io.write_attr("reduced_spacing",
                             1.0 / np.asarray(wfn.kgrid, dtype=np.float64))
        active_io.write_attr("reciprocal_lattice_cart", reciprocal)
        active_io.write_attr("irr_idx_k", np.asarray(sym.irr_idx_k, dtype=np.int32))
        active_io.write_attr("sym_idx_k", np.asarray(sym.sym_idx_k, dtype=np.int32))
        active_io.write_attr(
            "wfn_path_utf8",
            np.frombuffer(str(wfn_path).encode("utf-8"), dtype=np.uint8))
        active_io.write_attr(
            "wfn_fingerprint_utf8",
            np.frombuffer(
                str(wfn_fingerprint).encode("utf-8"), dtype=np.uint8).astype(np.int32))
        active_io.write_attr("polar_rcond", np.float64(rcond))
        if hubbard_provenance is not None:
            active_io.write_attr(
                HUBBARD_PROVENANCE_ATTR,
                np.frombuffer(str(hubbard_provenance).encode("utf-8"),
                              dtype=np.uint8).astype(np.int32))
        active_io.write_attr("energy_units_ry", np.int32(1))
        active_io.write_attr("velocity_units_ry_bohr", np.int32(1))
        active_io.write_attr("velocity_frame_cartesian", np.int32(1))
        active_io.write_attr("reciprocal_units_bohr_inverse", np.int32(1))
        active_io.write_attr("links_symmetry_reduced", np.int32(bool(reduced)))
        active_io.write_attr("links_minimal_orbits", np.int32(bool(reduced)))
        active_io.write_attr("connection_complete", np.int32(0))
        active_io.write_attr("velocity_validation_complete", np.int32(0))
        active_io.write_attr("velocity_validation_passed", np.int32(0))
    if return_position_dir_major and position_dir_major is not None:
        from common.gpu_utils import device_budget_bytes
        per_rank = float(position_dir_major.nbytes) / max(1, int(mesh.size))
        if per_rank <= 0.20 * float(device_budget_bytes()):
            return position_dir_major
    return None


def _link_center_tile(mesh, *, nbands: int, nspinor: int, file_nspinor: int,
                      ngkmax: int, n_dir: int, n_centers: int,
                      budget_bytes: float | None = None) -> tuple[int, bool]:
    """``(tile, hold)``: link centres per collective read, from the fixed tile (``runtime.tiles``).

    Per rank, a one-k sphere on the loader's band-sharded layout is
    ``s = 16 nb_pad ns ngkmax / P`` bytes (``s_f`` at the file's spinor
    count).  A tile of ``T`` centres holds its ``T`` centre spheres and the
    union of their forward neighbours, at most ``n_dir T``, and its solved
    links until their one hyperslab write (``l = 16 nb_pad^2 / P`` per
    edge).  Two phases bound the stage (measured per rank on KNiF3, 840
    bands, P4):

    * the union read: the loader holds three copies of each row it reads
      (raw parent window, unfold input, output; ``s + 2 s_f``, plus ``s_f``
      for a bispinor lift) and its replicated phase row (``16 ngkmax``), so
      a centre costs ``s + n_dir (s + 2 s_f [+ s_f] + 16 ngkmax + l)``;
    * the overlaps: the tile, the links and one edge's working set
      (``6 s``: the x-face centre, the gathered and masked neighbour, the
      contraction), so a centre costs ``(1 + n_dir) s + n_dir l``.

    The tile is the most centres that fit the tile cap in both phases.
    When ``budget_bytes`` is supplied (e.g. a 40–80 GiB GPU), the cap scales
    to ``min(8 * TILE_BYTES, 0.20 * budget_bytes)`` (at least ``TILE_BYTES``)
    so large supercells keep ``hold=True`` and fused tile reads instead of
    degrading to per-k ``WFN.h5`` reads and per-edge ``block_until_ready()``.
    ``hold`` is False when not even one centre fits: the stage then holds
    one centre and reads its neighbours one at a time, the pre-tile pattern
    (its measured peak, about ``8.4 s``, is the edge working set and two
    held spheres).  Shapes only: every rank computes the same plan.
    """
    from runtime.tiles import TILE_BYTES
    p = int(mesh.size)
    nb_pad = band_storage_extent(mesh, int(nbands))
    s = 16.0 * nb_pad * int(nspinor) * int(ngkmax) / p
    s_f = 16.0 * nb_pad * int(file_nspinor) * int(ngkmax) / p
    lift = s_f if int(nspinor) != int(file_nspinor) else 0.0
    links = 16.0 * nb_pad * nb_pad / p
    nd = int(n_dir)
    read = s + nd * (s + 2.0 * s_f + lift + 16.0 * int(ngkmax) + links)
    work = (1 + nd) * s + nd * links
    cap = (float(TILE_BYTES) if budget_bytes is None
           else max(float(TILE_BYTES), min(8.0 * float(TILE_BYTES), 0.20 * float(budget_bytes))))
    fit = int(min(cap // read,
                  (cap - 6.0 * s) // work))
    if fit < 1:
        return 1, False
    return min(fit, max(1, int(n_centers))), True


@lru_cache(maxsize=None)
def _sphere_row_kernel(mesh):
    """Row ``i`` of a band-sharded ``(n_k, nb, ns, ngk)`` tile as a one-k sphere (same layout)."""
    sphere = NamedSharding(mesh, band_sphere_spec())

    @partial(jax.jit, out_shardings=sphere)
    def row(tile, i):
        return jax.lax.dynamic_slice_in_dim(tile, i, 1, axis=0)

    return row


def _write_link_stage(
    path: str,
    *,
    wfn,
    sym,
    mesh,
    nbands: int,
    bispinor: bool = False,
    bispinor_lift: str | None = None,
    polar_plan,
    io=None,
    group: str = "",
    return_source_links: bool = False,
    defer_attrs: bool = False,
    preloaded_parent_psi=None,
    _force_full_bz: bool = False,
    allow_full_bz_fallback: bool = False,
):
    """Stream IBZ parent wavefunctions and write minimal-orbit links (A5a + A5b)."""
    from common.collectives import device_put_process_local
    from common.gpu_utils import device_budget_bytes
    from distrib_la import ROUTE_BATCH_RESHARD
    from runtime.tiles import TILE_BYTES
    from wfn_loader import IBZRows

    nb = int(nbands)
    kgrid = tuple(int(n) for n in np.asarray(wfn.kgrid).reshape(3))
    nk = int(sym.nk_tot)
    source_steps = wfn_link_stencil(wfn).steps
    nd = int(source_steps.shape[0])
    full_plus = build_neighbor_table(sym.kvecs_asints, wfn.kgrid, source_steps)

    reduced = (False if _force_full_bz
               else link_symmetry_reduction_applies(sym, kgrid, wfn=wfn, nbands=nb))
    table = _minimal_edge_orbit_table(sym, wfn, source_steps) if reduced else None
    if reduced:
        n_edges = int(table["n_orbits"])
        edge_k0 = np.asarray(table["orbit_rep_start_full"], dtype=np.int32)
        edge_k1 = np.asarray(table["orbit_rep_end_full"], dtype=np.int32)
        edge_step = np.asarray(table["orbit_rep_step"], dtype=np.int32)
        source_full = edge_k0
        n_rows_store = n_edges
        nd_store = 1
    else:
        source_full = np.arange(nk, dtype=np.int32)
        n_rows_store = nk
        nd_store = nd
        n_edges = nk * nd
        edge_k0 = np.repeat(source_full, nd) if nd else np.zeros((0,), dtype=np.int32)
        edge_k1 = full_plus.reshape(-1).astype(np.int32) if nd else np.zeros((0,), dtype=np.int32)
        edge_step = (np.tile(source_steps, (nk, 1)).astype(np.int32)
                     if nd else np.zeros((0, 3), dtype=np.int32))

    route = polar_plan.batched_route
    nb_pad = int(polar_plan.n)
    small_dilation = (2 * nb_pad <= 64)
    if route == ROUTE_BATCH_RESHARD:
        bytes_per_slot = 352 * nb_pad * nb_pad
        k_max = max(1, int((TILE_BYTES * 3 // 4) // max(bytes_per_slot, 1)))
        group_size = int(mesh.size) if small_dilation else min(64, k_max * int(mesh.size))
    else:
        group_size = 1

    log.debug(f"  parallel-transport links: {n_edges} edges "
              f"({'minimal orbits' if reduced else 'full BZ'}, of {nk * nd}), "
              f"group={group_size}, polar route={route}, matrix={nb_pad}, "
              "raw overlaps and links at P(None,x,y)")

    use_parent_overlap = (getattr(sym, "parent_k_domain", "ibz") != "full_bz")
    eff_lift = _resolve_pt_bispinor_lift(bispinor, bispinor_lift)
    ns = 4 if bispinor else int(wfn.nspinor)
    ngkmax = int(wfn.ngkmax)
    rep_sharding = NamedSharding(mesh, P())
    link_budget = float(device_budget_bytes())
    wraps = np.empty((n_edges, 3), dtype=np.int32)

    solved_chunks = []
    solved_edges = [0]
    sv_chunks = []
    written = [0]
    retained_slabs = [] if return_source_links else None
    concat_centres = _concat_centres_fn(mesh, nd_store)
    sewing = None

    io_cm = (
        nullcontext(io) if io is not None
        else SlabIO(path, mode="a", mesh=mesh, group=group)
    )
    with io_cm as active_io:
        links_created = [False]

        def _ensure_link_datasets():
            if links_created[0]:
                return
            active_io.create_dataset(
                LINKS_DATASET, shape=(n_rows_store, nd_store, nb, nb),
                dtype=np.complex128,
                attrs={
                    "k_storage": ("minimal_edge_orbits" if reduced
                                  else "full_bz_source_edges"),
                    "orientation": "L_d(k) X(k+b_d) L_d(k)^H",
                    "source_steps": ("link_stencil steps: one of each +/- pair "
                                     "of a Marzari-Vanderbilt shell set"),
                    "band_layout": "P(None,None,x,y)",
                    "gauge": "WfnLoader generated full-BZ gauge",
                })
            active_io.create_dataset(
                SINGULAR_VALUES_DATASET, shape=(n_rows_store, nd_store, nb),
                dtype=np.float64,
                attrs={
                    "k_storage": ("minimal_edge_orbits" if reduced
                                  else "full_bz_source_edges"),
                    "source_steps": "link_stencil steps",
                    "ordering": "descending",
                    "distribution": "replicated O(nband) diagnostic",
                })
            links_created[0] = True

        def write_complete(*, sync_after: bool = True):
            n_c = solved_edges[0] // nd_store if nd_store else 0
            if n_c == 0:
                return
            _ensure_link_datasets()
            total_e = n_c * nd_store
            if solved_edges[0] == total_e:
                chunks = tuple(solved_chunks)
                solved_chunks.clear()
                solved_edges[0] = 0
            else:
                chunks_list, rem = [], total_e
                while rem > 0:
                    c0 = solved_chunks[0]
                    n0 = int(c0.shape[0])
                    if n0 <= rem:
                        chunks_list.append(solved_chunks.pop(0))
                        rem -= n0
                    else:
                        chunks_list.append(c0[:rem])
                        solved_chunks[0] = c0[rem:]
                        rem = 0
                solved_edges[0] -= total_e
                chunks = tuple(chunks_list)
            centres_slab = concat_centres(*chunks)
            active_io.write_slab(
                LINKS_DATASET, centres_slab,
                offset=(written[0], 0, 0, 0),
                global_shape=(n_rows_store, nd_store, nb, nb))
            if retained_slabs is not None:
                retained_slabs.append(centres_slab)
            written[0] += n_c
            del chunks, centres_slab
            if sync_after:
                active_io.sync_writes()

        if n_edges > 0 and use_parent_overlap:
            # A5b: compute raw overlaps directly from IBZ parent WFNs — ZERO
            # full-BZ neighbor WFN unfolding!
            irr = np.asarray(sym.irr_idx_k, dtype=np.int32)
            sidx = np.asarray(sym.sym_idx_k, dtype=np.int32)
            nss = int(np.asarray(sym.sym_matrices).shape[0])
            Smk = np.asarray(sym.sym_mats_k, dtype=np.int64)
            Smk_inv = np.rint(np.linalg.inv(Smk)).astype(np.int64)
            tnp = np.asarray(sym.translations, dtype=np.float64)
            U_all = np.asarray(
                sym.spinor_action(np.arange(2 * nss, dtype=np.int32), nspinor=ns),
                dtype=np.complex128)
            Gu_all = np.empty((nk, 3), dtype=np.int64)
            for k in range(nk):
                sk = int(sidx[k])
                Gu_all[k] = sym.get_umklapp_vector(wfn, k, sk, int(irr[k]), Smk[sk])

            edge_p0 = irr[edge_k0]
            edge_p1 = irr[edge_k1]
            edge_s0 = sidx[edge_k0]
            edge_s1 = sidx[edge_k1]
            all_unique_parents = np.unique(np.concatenate([edge_p0, edge_p1]))

            # Index IBZ parent G-tables once (at most nk_red tables).
            parent_g_map: dict[int, tuple[np.ndarray, int, tuple]] = {}
            g_parents_all = wfn.gvecs(k=IBZRows(tuple(int(p) for p in all_unique_parents)))
            ngk_parents_all = wfn.ngk_valid(k=IBZRows(tuple(int(p) for p in all_unique_parents)))
            for idx_u, p in enumerate(all_unique_parents):
                gp = np.asarray(g_parents_all[idx_u], dtype=np.int32)
                ngp = int(ngk_parents_all[idx_u])
                parent_g_map[int(p)] = (gp, ngp, build_g_table_index(gp, ngp))

            # Bound how many IBZ parent spheres stay resident per tile.
            p_world = max(1, int(mesh.size))
            s_ibz = max(1.0, 16.0 * nb_pad * ns * ngkmax / p_world)
            cap = max(float(TILE_BYTES), min(8.0 * float(TILE_BYTES), 0.25 * link_budget))
            max_parents = max(2, int(cap // (2.0 * s_ibz)))

            # Partition edges sequentially into parent-bounded tiles (single tile in 99%+ of runs).
            edge_tiles: list[tuple[int, int, np.ndarray]] = []
            if int(all_unique_parents.size) <= max_parents:
                edge_tiles.append((0, n_edges, all_unique_parents))
            else:
                e0 = 0
                while e0 < n_edges:
                    pset: set[int] = set()
                    e1 = e0
                    while e1 < n_edges:
                        cand = pset | {int(edge_p0[e1]), int(edge_p1[e1])}
                        if len(cand) > max_parents and e1 > e0:
                            break
                        pset = cand
                        e1 += 1
                    edge_tiles.append((e0, e1, np.asarray(sorted(pset), dtype=np.int32)))
                    e0 = e1

            def _fallback_full_bz():
                solved_chunks.clear()
                solved_edges[0] = 0
                sv_chunks.clear()
                nk_full = int(sym.nk_tot)
                nk_ibz = int(getattr(sym, "nk_red", int(np.unique(sym.irr_idx_k).size)))
                clean_nb = _multiplet_clean_nbands_below(wfn, sym, nb)
                msg = (
                    f"parallel-transport links: top stabilizer multiplet truncated by WFN "
                    f"nb={nb} (nk_ibz={nk_ibz}, nk_full={nk_full}, "
                    f"~{nk_full / max(1, nk_ibz):.1f}x full-BZ expansion); "
                    f"nearest multiplet-clean band count is nb={clean_nb}."
                )
                if (nk_full >= 512 and nk_full >= 4 * max(1, nk_ibz)
                        and not bool(allow_full_bz_fallback)):
                    raise RuntimeError(
                        f"GATE pt_full_bz_fallback: {msg} Refusing dense full-BZ fallback "
                        f"without allow_full_bz_fallback=True; fix: use multiplet-clean "
                        f"nbands={clean_nb} or opt in explicitly with allow_full_bz_fallback=True."
                    )
                log.warning(f"  {msg} Falling back to full-BZ direct IBZ-parent links.")
                return _write_link_stage(
                    path, wfn=wfn, sym=sym, mesh=mesh, nbands=nb,
                    bispinor=bool(bispinor), bispinor_lift=eff_lift,
                    polar_plan=polar_plan, io=active_io,
                    return_source_links=return_source_links,
                    defer_attrs=defer_attrs,
                    preloaded_parent_psi=preloaded_parent_psi,
                    _force_full_bz=True,
                    allow_full_bz_fallback=allow_full_bz_fallback)

            if reduced and len(edge_tiles) > 1:
                for e in range(n_edges):
                    wraps[e] = g_wrap_for_step(
                        sym.unfolded_kpts, int(edge_k0[e]), int(edge_k1[e]),
                        edge_step[e], wfn.kgrid)
                sewing = _compute_minimal_edge_sewing_tables(
                    wfn=wfn, sym=sym, mesh=mesh, table=table,
                    orb_wraps=wraps, nb=nb, bispinor=bool(bispinor),
                    bispinor_lift=eff_lift)
                if sewing is None:
                    return _fallback_full_bz()

            preloaded_map = None
            preloaded_arr = None
            if preloaded_parent_psi is not None:
                p_arr, p_labels = preloaded_parent_psi
                if (p_labels is not None
                        and int(p_arr.shape[2]) == ns
                        and int(p_arr.shape[1]) >= nb):
                    preloaded_arr = p_arr
                    preloaded_map = {int(p): idx_p for idx_p, p in enumerate(p_labels)}

            scan_parent = _parent_edge_overlap_scan_fn(mesh, ns)
            zero3 = np.zeros(3, dtype=np.int32)
            for ti, (e0, e1, tile_parents) in enumerate(edge_tiles):
                m_e = e1 - e0
                parent_pos = {int(p): j for j, p in enumerate(tile_parents)}
                if (preloaded_map is not None
                        and all(int(p) in preloaded_map for p in tile_parents)):
                    from common.mtxel_sweep import slice_band_sphere
                    src_rows = np.asarray(
                        [preloaded_map[int(p)] for p in tile_parents], dtype=np.int32)
                    p_sliced = slice_band_sphere(preloaded_arr, nb, mesh)
                    if (int(src_rows.size) == int(p_sliced.shape[0])
                            and np.array_equal(src_rows, np.arange(src_rows.size, dtype=np.int32))):
                        parent_tile = p_sliced
                    else:
                        parent_tile = p_sliced[src_rows]
                else:
                    parent_tile = wfn.load(
                        bands=(0, nb),
                        k=IBZRows(tuple(int(p) for p in tile_parents)),
                        sharding=band_sphere_spec(),
                        bispinor=bool(bispinor),
                        bispinor_lift=eff_lift)

                p0_loc = np.empty((m_e,), dtype=np.int32)
                p1_loc = np.empty((m_e,), dtype=np.int32)
                trs0_np = np.empty((m_e,), dtype=bool)
                trs1_np = np.empty((m_e,), dtype=bool)
                w_spin_np = np.empty((m_e, ns, ns), dtype=np.complex128)
                g_idx_np = np.zeros((m_e, ngkmax), dtype=np.int32)
                tau_ph_np = np.zeros((m_e, ngkmax), dtype=np.complex128)

                for le, e in enumerate(range(e0, e1)):
                    k0 = int(edge_k0[e])
                    k1 = int(edge_k1[e])
                    p0 = int(edge_p0[e])
                    p1 = int(edge_p1[e])
                    s0 = int(edge_s0[e])
                    s1 = int(edge_s1[e])
                    gw = g_wrap_for_step(
                        sym.unfolded_kpts, k0, k1, edge_step[e], wfn.kgrid)
                    wraps[e] = gw
                    g0_arr, ng0, _ = parent_g_map[p0]
                    g1_arr, _, g1_idx = parent_g_map[p1]
                    G0 = g0_arr[:ng0].astype(np.int64)
                    S0, S1, S1_inv = Smk[s0], Smk[s1], Smk_inv[s1]
                    shift = -Gu_all[k0] + Gu_all[k1] + gw.astype(np.int64)
                    G1_tgt = (G0 @ S0.T + shift[None, :]) @ S1_inv.T
                    g_pad = np.zeros_like(g0_arr)
                    g_pad[:ng0] = G1_tgt
                    gi, gv = lookup_g_wrap_indexed(g1_idx, g_pad, zero3, ngk_center=ng0)

                    p0_loc[le] = parent_pos[p0]
                    p1_loc[le] = parent_pos[p1]
                    trs0_np[le] = (s0 >= nss)
                    trs1_np[le] = (s1 >= nss)
                    w_spin_np[le] = U_all[s0].conj().T @ U_all[s1]
                    g_idx_np[le] = gi
                    t0, t1 = tnp[s0 % nss], tnp[s1 % nss]
                    if np.any(np.abs(t0) > 1.0e-12) or np.any(np.abs(t1) > 1.0e-12):
                        G1_m = g1_arr[gi[:ng0]].astype(np.int64)
                        arg = (G0 @ S0.T) @ t0 - (G1_m @ S1.T) @ t1
                        tau_ph_np[le, :ng0] = np.where(gv[:ng0], np.exp(1j * arg), 0.0)
                    else:
                        tau_ph_np[le, :ng0] = gv[:ng0].astype(np.float64)

                p0_dev = device_put_process_local(p0_loc, rep_sharding)
                p1_dev = device_put_process_local(p1_loc, rep_sharding)
                t0_dev = device_put_process_local(trs0_np, rep_sharding)
                t1_dev = device_put_process_local(trs1_np, rep_sharding)
                w_dev = device_put_process_local(w_spin_np, rep_sharding)
                gi_dev = device_put_process_local(g_idx_np, rep_sharding)
                ph_dev = device_put_process_local(tau_ph_np, rep_sharding)

                for c0 in range(0, m_e, group_size):
                    c1 = min(m_e, c0 + group_size)
                    raw_chunk = scan_parent(
                        parent_tile,
                        p0_dev[c0:c1], p1_dev[c0:c1],
                        t0_dev[c0:c1], t1_dev[c0:c1],
                        w_dev[c0:c1], gi_dev[c0:c1], ph_dev[c0:c1])
                    link_chunk, val_chunk = polar_plan.batched(raw_chunk)
                    solved_chunks.append(link_chunk)
                    solved_edges[0] += int(link_chunk.shape[0])
                    sv_chunks.append(val_chunk[:, :nb])
                del p0_dev, p1_dev, t0_dev, t1_dev, w_dev, gi_dev, ph_dev

                if reduced and len(edge_tiles) == 1:
                    sewing = _compute_minimal_edge_sewing_tables(
                        wfn=wfn, sym=sym, mesh=mesh, table=table,
                        orb_wraps=wraps, nb=nb, bispinor=bool(bispinor),
                        bispinor_lift=eff_lift,
                        parent_tile=parent_tile, parent_pos_map=parent_pos)
                    if sewing is None:
                        del parent_tile
                        return _fallback_full_bz()
                del parent_tile
                write_complete(sync_after=(ti + 1 < len(edge_tiles)))
        elif n_edges > 0:
            # Trivial symmetry view (sym.parent_k_domain == "full_bz"): legacy full-BZ path.
            center_on_x, overlap_kernel = make_cross_k_overlap(mesh)
            stack_faces = _stack_faces_fn(mesh)
            scan_overlaps = _tile_overlap_scan_fn(mesh)
            overlaps = []
            g_index_cache: dict[int, tuple] = {}

            def _neighbor_g_index(neighbor_full: int):
                hit = g_index_cache.get(neighbor_full)
                if hit is None:
                    g_n = wfn.gvecs(k=[neighbor_full])[0]
                    ngn = int(wfn.ngk_valid(k=[neighbor_full])[0])
                    hit = build_g_table_index(g_n, ngn)
                    g_index_cache[neighbor_full] = hit
                return hit

            def flush():
                if not overlaps:
                    return
                link, values = polar_plan.batched(stack_faces(*overlaps))
                solved_chunks.append(link)
                solved_edges[0] += int(link.shape[0])
                sv_chunks.append(values[:, :nb])
                overlaps.clear()

            preloaded_full = None
            if preloaded_parent_psi is not None:
                p_arr, p_labels = preloaded_parent_psi
                if (p_labels is None
                        and int(p_arr.shape[0]) == nk
                        and int(p_arr.shape[2]) == ns
                        and int(p_arr.shape[1]) >= nb):
                    from common.mtxel_sweep import slice_band_sphere
                    preloaded_full = slice_band_sphere(p_arr, nb, mesh)

            tile, hold = _link_center_tile(
                mesh, nbands=nb, nspinor=ns,
                file_nspinor=int(wfn.nspinor), ngkmax=ngkmax, n_dir=nd,
                n_centers=nk, budget_bytes=link_budget)
            row = _sphere_row_kernel(mesh)
            for t0 in range(0, nk, tile):
                t1 = min(nk, t0 + tile)
                n_c_tile = t1 - t0
                if preloaded_full is not None:
                    center_tile = preloaded_full[t0:t1]
                    neighbor_rows = np.unique(full_plus[t0:t1])
                    neighbor_tile = (
                        preloaded_full[np.asarray(neighbor_rows, dtype=np.int32)]
                        if hold else None
                    )
                else:
                    center_tile = wfn.load(
                        bands=(0, nb), k=[int(k) for k in source_full[t0:t1]],
                        sharding=band_sphere_spec(), bispinor=bool(bispinor),
                        bispinor_lift=eff_lift)
                    neighbor_rows = np.unique(full_plus[t0:t1])
                    neighbor_tile = (wfn.load(
                        bands=(0, nb), k=[int(k) for k in neighbor_rows],
                        sharding=band_sphere_spec(), bispinor=bool(bispinor),
                        bispinor_lift=eff_lift)
                        if hold else None)
                neighbor_at = {int(k): j for j, k in enumerate(neighbor_rows)}

                if hold and not small_dilation:
                    neigh_idx_np = np.empty((n_c_tile, nd), dtype=np.int32)
                    g_idx_np = np.empty((n_c_tile, nd, ngkmax), dtype=np.int32)
                    g_val_np = np.empty((n_c_tile, nd, ngkmax), dtype=bool)
                    center_ids = [int(k) for k in source_full[t0:t1]]
                    g_centers = wfn.gvecs(k=center_ids)
                    ngk_centers = wfn.ngk_valid(k=center_ids)
                    for lc, ik in enumerate(range(t0, t1)):
                        g_center = g_centers[lc]
                        ngk_center = int(ngk_centers[lc])
                        for idir in range(nd):
                            neighbor_full = int(full_plus[ik, idir])
                            wrap = g_wrap_for_step(
                                sym.unfolded_kpts, ik, neighbor_full,
                                source_steps[idir], wfn.kgrid)
                            wraps[ik * nd + idir] = wrap
                            g_index, g_valid = lookup_g_wrap_indexed(
                                _neighbor_g_index(neighbor_full),
                                g_center, wrap, ngk_center=ngk_center)
                            neigh_idx_np[lc, idir] = neighbor_at[neighbor_full]
                            g_idx_np[lc, idir] = g_index
                            g_val_np[lc, idir] = g_valid
                    c_idx_dev = device_put_process_local(
                        np.arange(n_c_tile, dtype=np.int32), rep_sharding)
                    neigh_idx_dev = device_put_process_local(neigh_idx_np, rep_sharding)
                    g_idx_dev = device_put_process_local(g_idx_np, rep_sharding)
                    g_val_dev = device_put_process_local(g_val_np, rep_sharding)
                    c_chunk = max(1, group_size // nd)
                    for c0 in range(0, n_c_tile, c_chunk):
                        c1 = min(n_c_tile, c0 + c_chunk)
                        raw_chunk = scan_overlaps(
                            center_tile, neighbor_tile,
                            c_idx_dev[c0:c1], neigh_idx_dev[c0:c1],
                            g_idx_dev[c0:c1], g_val_dev[c0:c1])
                        n_sub = int(raw_chunk.shape[0])
                        for se0 in range(0, n_sub, group_size):
                            se1 = min(n_sub, se0 + group_size)
                            sub = (raw_chunk if (se0 == 0 and se1 == n_sub)
                                   else raw_chunk[se0:se1])
                            link_chunk, val_chunk = polar_plan.batched(sub)
                            solved_chunks.append(link_chunk)
                            solved_edges[0] += int(link_chunk.shape[0])
                            sv_chunks.append(val_chunk[:, :nb])
                    del c_idx_dev, neigh_idx_dev, g_idx_dev, g_val_dev
                else:
                    for ik in range(t0, t1):
                        center_x = center_on_x(
                            center_tile if n_c_tile == 1
                            else row(center_tile, np.int32(ik - t0)))
                        g_center = wfn.gvecs(k=[ik])[0]
                        ngk_center = int(wfn.ngk_valid(k=[ik])[0])
                        for idir in range(nd):
                            neighbor_full = int(full_plus[ik, idir])
                            wrap = g_wrap_for_step(
                                sym.unfolded_kpts, ik, neighbor_full,
                                source_steps[idir], wfn.kgrid)
                            wraps[ik * nd + idir] = wrap
                            g_index, g_valid = lookup_g_wrap_indexed(
                                _neighbor_g_index(neighbor_full),
                                g_center, wrap, ngk_center=ngk_center)
                            neighbor_xy = (
                                row(neighbor_tile, np.int32(neighbor_at[neighbor_full]))
                                if hold else (
                                    row(preloaded_full, np.int32(neighbor_full))
                                    if preloaded_full is not None
                                    else wfn.load(
                                        bands=(0, nb), k=[neighbor_full],
                                        sharding=band_sphere_spec(),
                                        bispinor=bool(bispinor),
                                        bispinor_lift=eff_lift)))
                            raw = overlap_kernel(center_x, neighbor_xy, g_index, g_valid)
                            if not hold:
                                raw.block_until_ready()
                            overlaps.append(raw)
                            del neighbor_xy
                            if len(overlaps) == group_size:
                                flush()
                        del center_x
                del center_tile, neighbor_tile
                flush()
                write_complete(sync_after=(t1 < nk))
            flush()

        write_complete(sync_after=False)
        _ensure_link_datasets()
        if written[0] != (n_rows_store if nd else 0):
            raise AssertionError(
                f"parallel-transport links: {written[0]} of {n_rows_store} rows written")
        singular_values_device = (
            jnp.concatenate(sv_chunks, axis=0).reshape(n_rows_store, nd_store, nb)
            if nd else jnp.zeros((n_rows_store, 0, nb), dtype=jnp.float64))
        singular_values_device = jax.lax.with_sharding_constraint(
            singular_values_device, NamedSharding(mesh, P()))
        active_io.write_slab(
            SINGULAR_VALUES_DATASET, singular_values_device,
            global_shape=(n_rows_store, nd_store, nb))
        if reduced:
            link_attrs = (
                ("source_steps", source_steps),
                ("source_full_ids", source_full),
                ("source_neighbor_full_ids", edge_k1[:, None]),
                ("orbit_rep_end_full", edge_k1),
                ("orbit_rep_direction",
                 np.asarray(table["orbit_rep_direction"], dtype=np.int32)),
                ("orbit_rep_step", edge_step),
                ("orbit_weights",
                 np.asarray(table["orbit_weights"], dtype=np.int32)),
                ("g_wrap_ibz", wraps[:, None, :]),
                ("full_forward_neighbors", full_plus),
                ("links_symmetry_reduced", np.int32(1)),
                ("links_minimal_orbits", np.int32(1)),
            )
        else:
            link_attrs = (
                ("source_steps", source_steps),
                ("source_full_ids", source_full),
                ("source_neighbor_full_ids", full_plus),
                ("g_wrap_ibz", wraps.reshape(nk, nd, 3)),
                ("full_forward_neighbors", full_plus),
                ("links_symmetry_reduced", np.int32(0)),
                ("links_minimal_orbits", np.int32(0)),
            )
        if not defer_attrs:
            for attr_name, attr_val in link_attrs:
                active_io.write_attr(attr_name, attr_val)
    if return_source_links:
        block_sharding = NamedSharding(mesh, P(None, None, "x", "y"))
        if nd == 0:
            source_links = jax.lax.with_sharding_constraint(
                jnp.zeros((n_rows_store, 0, nb_pad, nb_pad), dtype=jnp.complex128),
                block_sharding)
        elif len(retained_slabs) == 1:
            source_links = retained_slabs[0]
        else:
            source_links = jax.lax.with_sharding_constraint(
                jnp.concatenate(retained_slabs, axis=0), block_sharding)
        if nb_pad > nb and nd > 0:
            source_links = _zero_past_judged_sharded(source_links, nb, mesh=mesh)
        return full_plus, source_full, source_steps, source_links, link_attrs, table, sewing
    return full_plus, source_full, source_steps, table, sewing


def _write_connection_stage(
    path: str,
    *,
    wfn,
    sym,
    mesh,
    nbands: int,
    bispinor: bool = False,
    bispinor_lift: str | None = None,
    full_plus: np.ndarray,
    source_full: np.ndarray,
    source_steps: np.ndarray,
    return_links_state: bool = False,
    preloaded_source_links=None,
    preloaded_collapsed_position=None,
    io=None,
    group: str = "",
    deferred_link_attrs=None,
    edge_table=None,
    edge_sewing=None,
    write_berry_connection: bool = False,
):
    """Unfold links (in-memory or via SlabIO) and write the Berry connection once."""
    from distrib_la import cuda_lhs_jit

    nb = int(nbands)
    eff_lift = _resolve_pt_bispinor_lift(bispinor, bispinor_lift)
    nb_storage = band_storage_extent(mesh, nb)
    table = edge_table
    sewing = edge_sewing
    reduced = table is not None
    if not reduced and int(source_full.size) != int(sym.nk_tot):
        raise ValueError(
            "unreduced link storage must cover the full BZ; got "
            f"{int(source_full.size)} source rows for nk_tot={int(sym.nk_tot)}")
    block_spec = P(None, None, "x", "y")
    block_sharding = NamedSharding(mesh, block_spec)
    band_matmul, _ = _pt_face_matmuls(mesh, nb_storage)
    dag_fn = partial(_sharded_dagger, mesh=mesh)

    io_cm = (
        nullcontext(io) if io is not None
        else SlabIO(path, mode="a", mesh=mesh, group=group)
    )
    with io_cm as active_io:
        nd = int(np.asarray(source_steps).shape[0])
        nd_store = 1 if reduced else nd
        if preloaded_source_links is not None:
            source_links = preloaded_source_links
        else:
            active_io.create_dataset(
                LINKS_DATASET,
                shape=(int(source_full.size), nd_store, nb, nb),
                dtype=np.complex128,
            )
            source_links = active_io.read_slab(
                LINKS_DATASET,
                shape=(int(source_full.size), nd_store, nb_storage, nb_storage),
                partition_spec=block_spec)
        if table is None:
            full_target_major = source_links
        else:
            if sewing is None:
                n_orbits = int(table["n_orbits"])
                orb_wraps = np.empty((n_orbits, 3), dtype=np.int32)
                for o in range(n_orbits):
                    orb_wraps[o] = g_wrap_for_step(
                        sym.unfolded_kpts,
                        int(table["orbit_rep_start_full"][o]),
                        int(table["orbit_rep_end_full"][o]),
                        table["orbit_rep_step"][o], wfn.kgrid)
                sewing = _compute_minimal_edge_sewing_tables(
                    wfn=wfn, sym=sym, mesh=mesh, table=table,
                    orb_wraps=orb_wraps, nb=nb,
                    bispinor=bool(bispinor), bispinor_lift=eff_lift)
                if sewing is None:
                    raise RuntimeError(
                        "parallel-transport connection stage received a reduced "
                        "edge_table whose top stabilizer multiplet is truncated "
                        f"at nbands={nb}; _write_link_stage should have fallen "
                        "back to full-BZ links")
            full_target_major = _unfold_minimal_orbit_links(
                source_links,
                mesh=mesh,
                nb_logical=nb,
                orbit_idx=table["orbit_idx"],
                reverse=table["reverse"],
                antiunitary=table["antiunitary"],
                sewing=sewing,
            )
        full_links = _moveaxis_k_dir_fn(mesh)(full_target_major)

        stencil = wfn_link_stencil(wfn)
        position = None
        if COLLAPSED_AXIS in stencil.axis_rules:
            if (preloaded_collapsed_position is not None
                    and tuple(preloaded_collapsed_position.shape)
                    == (3, int(sym.nk_tot), nb_storage, nb_storage)):
                position = preloaded_collapsed_position
                if nb_storage > nb:
                    position = _zero_past_judged_sharded(position, nb, mesh=mesh)
            else:
                position = load_parallel_transport_tensor(
                    active_io, COLLAPSED_POSITION_DATASET,
                    mesh=mesh, nk=int(sym.nk_tot), nb_storage=nb_storage,
                    nb_logical=nb, sym=sym)

        position_sharding = block_sharding if position is not None else None
        @cuda_lhs_jit(mesh, in_shardings=(block_sharding, position_sharding),
                      out_shardings=block_sharding)
        def _connection(links, position):
            return link_connection(
                links, full_plus, stencil, band_matmul=band_matmul,
                collapsed_position=position, dagger_fn=dag_fn)

        connection_reduced = _connection(full_links, position)
        connection_reduced = jax.lax.with_sharding_constraint(
            connection_reduced, block_sharding)

        reciprocal = (
            np.asarray(wfn.bvec, dtype=np.float64) * float(wfn.blat))
        try:
            from gw.qsgw_head import reduced_covector_to_cartesian
        except (ImportError, AttributeError) as exc:
            raise RuntimeError(
                "parallel-transport connection conversion requires "
                "gw.qsgw_head.reduced_covector_to_cartesian; merge the QSGW "
                "head service lane") from exc

        @partial(jax.jit, out_shardings=block_sharding)
        def _to_cart(A):
            out = reduced_covector_to_cartesian(A, reciprocal)
            out = jax.lax.with_sharding_constraint(out, block_sharding)
            return 0.5 * (out + _sharded_dagger(out, mesh))

        connection_cart = _to_cart(connection_reduced)
        cart_scale = float(jax.device_get(jnp.max(jnp.abs(connection_cart))))
        if not np.isfinite(cart_scale) or cart_scale == 0.0:
            raise ValueError(
                "PT-CONNECTION-ZERO refusal: the Berry connection assembled "
                f"to max|A_cart| = {cart_scale}, i.e. an all-zero (or "
                "non-finite) block, and an artifact stamped "
                "connection_complete=1 over it is indistinguishable from a "
                "completed one to every consumer.  Refusing to write it.  "
                f"got: link stage "
                f"{'symmetry-reduced' if reduced else 'full-BZ'}, "
                f"{int(source_full.size)} source rows, nk_tot="
                f"{int(sym.nk_tot)}.  want: a finite, nonzero connection.  "
                "fix: check that the link stage actually streamed "
                "wavefunctions for this deck before re-running the "
                "connection stage.  doc: "
                "docs/architecture/symmetry_register.md")
        if write_berry_connection:
            connection_shape = (3, int(sym.nk_tot), nb, nb)
            active_io.write_slab(
                CONNECTION_REDUCED_DATASET, connection_reduced,
                global_shape=connection_shape)
            active_io.write_slab(
                CONNECTION_CART_DATASET, connection_cart,
                global_shape=connection_shape)
        del connection_reduced, connection_cart
        if deferred_link_attrs is not None:
            for attr_name, attr_val in deferred_link_attrs:
                active_io.write_attr(attr_name, attr_val)
        if table is not None:
            active_io.write_attr("directed_edge_source_row", table["orbit_idx"])
            active_io.write_attr(
                "directed_edge_source_direction", table["source_direction"])
            active_io.write_attr("directed_edge_sym_idx", table["sym_idx"])
            active_io.write_attr("directed_edge_reverse", table["reverse"])
            active_io.write_attr("directed_edge_antiunitary", table["antiunitary"])
            active_io.write_attr("directed_edge_phase", sewing["edge_phase"])
            active_io.write_attr("directed_edge_sew_start_id", sewing["sew_left_id"])
            active_io.write_attr("directed_edge_sew_end_id", sewing["sew_right_id"])
            active_io.write_attr("sew_count", sewing["sew_count"])
            active_io.write_attr("sew_diag", sewing["sew_diag"])
            active_io.write_attr("sew_block_meta", sewing["sew_block_meta"])
            active_io.write_attr("sew_block_data", sewing["sew_block_data"])
        active_io.write_attr("connection_complete", np.int32(1))
    if return_links_state:
        links_padded = _add_pad_identity_links(full_links, nb, mesh)
        return links_padded, np.asarray(full_plus, dtype=np.int64), position
    return None


def write_parallel_transport_artifact(
    path: str | Path,
    *,
    wfn,
    sym,
    mesh,
    nbands: int,
    bispinor: bool = False,
    bispinor_lift: str | None = None,
    batched_route: str = "auto",
    eigh_backend: str = "auto",
    rcond: float = 1.0e-10,
    return_links_state: bool = False,
    preloaded_collapsed_position=None,
    preloaded_parent_psi=None,
    allow_full_bz_fallback: bool = False,
    group: str = "",
    write_berry_connection: bool = False,
    io=None,
):
    """Append streamed links and the full-BZ connection to an initialized file."""
    kgrid = tuple(int(n) for n in np.asarray(wfn.kgrid).reshape(3))
    bad_axes = undersampled_link_axes(kgrid)
    if bad_axes:
        raise ValueError(
            "PT-LINK-STENCIL-UNSUPPORTED refusal: a reduced axis with "
            "exactly two mesh points supports no finite difference (its "
            "+/-1 neighbours coincide) and is not a collapsed vacuum "
            "direction either.\n"
            f"  got:  kgrid={kgrid}, two-point axes {', '.join(bad_axes)}\n"
            "  want: >= 3 mesh points (second-order stencil), >= "
            f"{MIN_STENCIL_POINTS} (fourth-order), or exactly 1 (a "
            "collapsed axis, taken through the real-space position "
            "operator)\n"
            "  fix:  densify the axis to >= 3 points or collapse it to 1\n"
            "  doc:  common.parallel_transport.link_stencil_orders")
    plan_polar, _, _ = _require_service_apis()
    nb = int(nbands)
    nb_padded = band_storage_extent(mesh, nb)
    from common.gpu_utils import device_budget_bytes, shared_device_room
    polar_plan = plan_polar(
        mesh, n=nb_padded, backend=str(eigh_backend), rcond=float(rcond),
        batched_route=str(batched_route),
        budget_bytes=shared_device_room("parallel_transport polar factor"))
    reduced = link_symmetry_reduction_applies(sym, kgrid, wfn=wfn, nbands=nb)
    source_steps = wfn_link_stencil(wfn).steps
    if reduced:
        n_stored_edges = int(_minimal_edge_orbit_table(sym, wfn, source_steps)["n_orbits"])
    else:
        n_stored_edges = int(sym.nk_tot) * int(source_steps.shape[0])
    links_per_rank = (
        float(n_stored_edges) * float(nb_padded) * float(nb_padded) * 16.0
        / max(1, int(mesh.size)))
    eff_lift = _resolve_pt_bispinor_lift(bispinor, bispinor_lift)
    keep_links = links_per_rank <= 0.25 * float(device_budget_bytes())
    if keep_links:
        grp_s = str(group or "").strip("/")
        io_cm = (
            nullcontext(io.scoped(grp_s) if (grp_s and getattr(io, "group", "") != grp_s) else io)
            if io is not None
            else SlabIO(str(path), mode="a", mesh=mesh, group=grp_s)
        )
        with io_cm as active_io:
            (full_plus, source_full, source_steps, source_links, link_attrs,
             tbl, sewing) = _write_link_stage(
                str(path), wfn=wfn, sym=sym, mesh=mesh, nbands=nb,
                bispinor=bool(bispinor), bispinor_lift=eff_lift,
                polar_plan=polar_plan,
                io=active_io, return_source_links=True, defer_attrs=True,
                preloaded_parent_psi=preloaded_parent_psi,
                allow_full_bz_fallback=allow_full_bz_fallback)
            return _write_connection_stage(
                str(path), wfn=wfn, sym=sym, mesh=mesh, nbands=nb,
                bispinor=bool(bispinor), bispinor_lift=eff_lift,
                full_plus=full_plus, source_full=source_full,
                source_steps=source_steps,
                return_links_state=return_links_state,
                preloaded_source_links=source_links,
                preloaded_collapsed_position=preloaded_collapsed_position,
                io=active_io, deferred_link_attrs=link_attrs,
                edge_table=tbl, edge_sewing=sewing,
                write_berry_connection=bool(write_berry_connection))
    full_plus, source_full, source_steps, tbl, sewing = _write_link_stage(
        str(path), wfn=wfn, sym=sym, mesh=mesh, nbands=nb,
        bispinor=bool(bispinor), bispinor_lift=eff_lift,
        polar_plan=polar_plan, group=group,
        preloaded_parent_psi=preloaded_parent_psi,
        allow_full_bz_fallback=allow_full_bz_fallback)
    return _write_connection_stage(
        str(path), wfn=wfn, sym=sym, mesh=mesh, nbands=nb,
        bispinor=bool(bispinor), bispinor_lift=eff_lift,
        full_plus=full_plus, source_full=source_full,
        source_steps=source_steps,
        return_links_state=return_links_state,
        preloaded_collapsed_position=preloaded_collapsed_position,
        edge_table=tbl, edge_sewing=sewing, group=group,
        write_berry_connection=bool(write_berry_connection))


def _dagger(matrices):
    return jnp.swapaxes(jnp.conj(matrices), -1, -2)


@lru_cache(maxsize=None)
def _sharded_dagger_kernel(mesh, ndim: int, nb: int):
    """Cached P2P ``ppermute`` conjugate-transpose for ``(..., nb, nb)`` on ``P(..., 'x', 'y')``."""
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    spec = P(*(None,) * (int(ndim) - 2), "x", "y")
    sharding = NamedSharding(mesh, spec)
    if px == py and int(nb) % px == 0:
        perm = ([(y * px + x, x * px + y) for x in range(px) for y in range(px)]
                if px > 1 else None)

        def _dag(a_loc):
            a_t = a_loc if perm is None else jax.lax.ppermute(a_loc, ("x", "y"), perm)
            return jnp.swapaxes(jnp.conj(a_t), -1, -2)

        return jax.jit(jax.shard_map(
            _dag, mesh=mesh, in_specs=spec, out_specs=spec, check_vma=False))
    return jax.jit(_dagger, out_shardings=sharding)


def _sharded_dagger(A, mesh):
    """Conjugate-transpose ``(..., nb, nb)`` staying at ``P(..., 'x', 'y')``."""
    return _sharded_dagger_kernel(mesh, int(A.ndim), int(A.shape[-1]))(A)


def hermitianize_band_face(A, mesh):
    """Return ``0.5 * (A + A^dagger)`` preserving ``P(..., 'x', 'y')`` sharding."""
    return 0.5 * (A + _sharded_dagger(A, mesh))


@lru_cache(maxsize=None)
def _add_pad_identity_kernel(mesh, nb_storage: int):
    """Add identity on pad diagonal ``[nb, nb_storage)`` inside 2D ``shard_map``."""
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    nbx, nby = int(nb_storage) // px, int(nb_storage) // py

    def _add_loc(links_loc, nb_s):
        m_idx = jax.lax.axis_index("x") * nbx + jnp.arange(nbx, dtype=jnp.int32)
        n_idx = jax.lax.axis_index("y") * nby + jnp.arange(nby, dtype=jnp.int32)
        pad_diag = ((m_idx >= nb_s)[:, None] & (m_idx[:, None] == n_idx[None, :]))[None, None]
        return links_loc + pad_diag.astype(links_loc.dtype)

    return jax.jit(jax.shard_map(
        _add_loc, mesh=mesh,
        in_specs=(P(None, None, "x", "y"), P()),
        out_specs=P(None, None, "x", "y"),
        check_vma=False))


def _add_pad_identity_links(links, nb_logical: int, mesh):
    """Set pad diagonal ``[nb_logical, nb_storage)`` to 1 without replicated ``nb^2`` arrays."""
    nb_storage = int(links.shape[-1])
    nb = int(nb_logical)
    if nb_storage <= nb:
        return links
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    if nb_storage % px == 0 and nb_storage % py == 0:
        from common.collectives import device_put_process_local
        nb_dev = device_put_process_local(np.int32(nb), NamedSharding(mesh, P()))
        return _add_pad_identity_kernel(mesh, nb_storage)(links, nb_dev)
    idx = jnp.arange(nb_storage, dtype=jnp.int32)
    pad_diag = ((idx >= nb)[:, None] & (idx[:, None] == idx[None, :]))[None, None]
    return links + pad_diag.astype(links.dtype)


def head_velocity_set(occupations_kn, tol: float = 1.0e-10):
    """``[k, m, n]`` mask of the velocity elements a q->0 head reads.

    Transitions ``|f_m - f_n| > tol`` (off-diagonal) and, on a metal, the
    diagonal of partly filled states (the Fermi velocities of the Drude
    term).  Empty-empty and full-full blocks are not read.
    """
    f = jnp.asarray(occupations_kn)
    nb = int(f.shape[-1])
    idx = jnp.arange(nb, dtype=jnp.int32)
    diagonal = (idx[:, None] == idx[None, :])[None]
    transition = (jnp.abs(f[:, :, None] - f[:, None, :]) > tol) & ~diagonal
    partial = (f > tol) & (f < 1.0 - tol)
    return transition | (diagonal & partial[:, :, None])


@lru_cache(maxsize=None)
def _zero_past_judged_kernel(mesh, nb: int):
    """Cached 2D ``shard_map`` kernel zeroing rows/cols ``>= judged``."""
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    nbx, nby = int(nb) // px, int(nb) // py

    def _mask_loc(a, judged_s):
        m_idx = jax.lax.axis_index("x") * nbx + jnp.arange(nbx, dtype=jnp.int32)
        n_idx = jax.lax.axis_index("y") * nby + jnp.arange(nby, dtype=jnp.int32)
        keep = ((m_idx < judged_s)[:, None] & (n_idx < judged_s)[None, :])[None, None]
        return jnp.where(keep, a, 0.0)

    return jax.jit(jax.shard_map(
        _mask_loc, mesh=mesh,
        in_specs=(P(None, None, "x", "y"), P()),
        out_specs=P(None, None, "x", "y"),
        check_vma=False))


def _zero_past_judged_sharded(arr, judged: int, *, mesh):
    """Zero rows/cols ``>= judged`` inside a 2D ``shard_map`` (no ``(nb, nb)`` bool)."""
    nb = int(arr.shape[-1])
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    if nb % px == 0 and nb % py == 0:
        from common.collectives import device_put_process_local
        j_dev = device_put_process_local(np.int32(judged), NamedSharding(mesh, P()))
        return _zero_past_judged_kernel(mesh, nb)(arr, j_dev)
    idx = jnp.arange(nb, dtype=jnp.int32)
    block = ((idx < judged)[:, None] & (idx < judged)[None, :])[None, None]
    return jnp.where(block, arr, 0.0)


@lru_cache(maxsize=None)
def _velocity_validation_stats_kernel(mesh, nb: int):
    """Cached single-pass ``shard_map`` for head, transition, per-axis, and entrywise stats."""
    from lxkit import ordered_psum

    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    nbx, nby = int(nb) // px, int(nb) // py

    def _local(rec_loc, ex_loc, en_rep, occ_rep, tol_s, atol_s, rtol_s):
        m_idx = jax.lax.axis_index("x") * nbx + jnp.arange(nbx, dtype=jnp.int32)
        n_idx = jax.lax.axis_index("y") * nby + jnp.arange(nby, dtype=jnp.int32)
        f_m = jnp.take(occ_rep, m_idx, axis=1)  # (nk, nbx)
        f_n = jnp.take(occ_rep, n_idx, axis=1)  # (nk, nby)
        e_m = jnp.take(en_rep, m_idx, axis=1)   # (nk, nbx)
        e_n = jnp.take(en_rep, n_idx, axis=1)   # (nk, nby)

        diag = (m_idx[:, None] == n_idx[None, :])[None, :, :]          # (1, nbx, nby)
        occ_diff = jnp.abs(f_m[:, :, None] - f_n[:, None, :]) > tol_s
        partial_m = (f_m > tol_s) & (f_m < 1.0 - tol_s)
        head_set = ((occ_diff & ~diag) | (diag & partial_m[:, :, None]))[None]

        diff = rec_loc - ex_loc
        err = jnp.abs(diff)
        ex_abs = jnp.abs(ex_loc)
        diff2 = err * err
        ex2 = ex_abs * ex_abs
        rec2 = jnp.real(jnp.conj(rec_loc) * rec_loc)

        head_err2 = jnp.sum(jnp.where(head_set, diff2, 0.0))
        head_ref2 = jnp.sum(jnp.where(head_set, ex2, 0.0))

        delta_e = e_m[:, :, None] - e_n[:, None, :]
        trans = ((delta_e > 0.0) & occ_diff)[None]
        ex_norm2 = jnp.sum(jnp.where(trans, ex2, 0.0))
        rec_norm2 = jnp.sum(jnp.where(trans, rec2, 0.0))
        trans_err2 = jnp.sum(jnp.where(trans, diff2, 0.0))
        ovlp = jnp.sum(jnp.where(trans, jnp.conj(ex_loc) * rec_loc, 0.0 + 0.0j))

        max_err_ax = jnp.max(err.reshape(3, -1), axis=1)
        max_ex_ax = jnp.max(ex_abs.reshape(3, -1), axis=1)
        max_abs = jnp.max(max_err_ax)
        max_rel = jnp.max(err / jnp.maximum(ex_abs, atol_s))
        max_diag = jnp.max(jnp.where(diag[None], err, 0.0))
        max_off = jnp.max(jnp.where(~diag[None], err, 0.0))
        entry_fail = jnp.any(err > atol_s + rtol_s * ex_abs).astype(jnp.float64)

        sums_loc = jnp.stack([
            head_err2, head_ref2, ex_norm2, rec_norm2, trans_err2,
            jnp.real(ovlp), jnp.imag(ovlp),
        ])
        maxs_loc = jnp.concatenate([
            max_err_ax, max_ex_ax,
            jnp.stack([max_abs, max_rel, max_diag, max_off, entry_fail]),
        ])
        if px * py > 1:
            axes = ("x", "y")
            sums = ordered_psum(sums_loc, axes)
            maxs = jax.lax.pmax(maxs_loc, axes)
        else:
            sums = sums_loc
            maxs = maxs_loc
        return sums, maxs

    return jax.jit(jax.shard_map(
        _local, mesh=mesh,
        in_specs=(P(None, None, "x", "y"), P(None, None, "x", "y"),
                  P(), P(), P(), P(), P()),
        out_specs=(P(), P()),
        check_vma=False))


def _sharded_velocity_validation_stats(
    reconstructed, exact, energies, occupations, *, mesh, tol: float = 1.0e-10,
    include_entrywise: bool = False, atol: float = 0.0, rtol: float = 0.0,
):
    """Compute head-set, transition, per-axis (and optionally entrywise) metrics lazily inside ``shard_map``.

    Never materializes any ``(nk, nb, nb)`` boolean or float64 mask or
    replicated ``np.eye(nb)``: each rank evaluates masks on the fly over its
    own ``(nbx, nby)`` shard and reduces only packed scalars via one
    ``ordered_psum`` and one ``pmax``.
    """
    nb = int(reconstructed.shape[-1])
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    if nb % px == 0 and nb % py == 0:
        from common.collectives import device_put_process_local, gather_to_host, replicate_to_mesh

        rep = NamedSharding(mesh, P())

        def _rep(x):
            if isinstance(x, jax.Array):
                sh = getattr(x, "sharding", None)
                if isinstance(sh, NamedSharding) and sh.mesh == mesh and sh.is_fully_replicated:
                    return x
                x = gather_to_host(x)
            return replicate_to_mesh(np.asarray(x, dtype=np.float64), mesh)

        en_rep_in = _rep(energies)
        occ_rep_in = _rep(occupations)
        tol_dev = device_put_process_local(np.float64(tol), rep)
        atol_dev = device_put_process_local(np.float64(max(float(atol), 1.0e-300) if not include_entrywise else float(atol)), rep)
        rtol_dev = device_put_process_local(np.float64(rtol), rep)

        sums, maxs = _velocity_validation_stats_kernel(mesh, nb)(
            reconstructed, exact, en_rep_in, occ_rep_in,
            tol_dev, atol_dev, rtol_dev)
        head_err2, head_ref2, ex_norm2, rec_norm2, trans_err2, ov_re, ov_im = (
            sums[0], sums[1], sums[2], sums[3], sums[4], sums[5], sums[6])
        max_err_ax = maxs[:3]
        max_ex_ax = maxs[3:6]
        head_set_rel = jnp.sqrt(head_err2 / jnp.maximum(head_ref2, 1.0e-60))
        exact_norm = jnp.sqrt(ex_norm2)
        reconstructed_norm = jnp.sqrt(rec_norm2)
        transition_error = jnp.sqrt(trans_err2)
        denom = jnp.maximum(exact_norm * reconstructed_norm, jnp.asarray(1.0e-30))
        out6 = (
            head_set_rel, max_err_ax, max_ex_ax,
            transition_error / jnp.maximum(exact_norm, 1.0e-30),
            ov_re / denom, ov_im / denom,
        )
        if not include_entrywise:
            return out6
        return out6 + (maxs[6], maxs[7], maxs[8], maxs[9], maxs[10] == 0.0)

    # Fallback for tiny unpadded non-divisible unit tests.
    head_set = head_velocity_set(occupations, tol=tol)[None]
    axis_error = jnp.abs(reconstructed - exact)
    ex_abs = jnp.abs(exact)
    head_set_rel = jnp.sqrt(
        ordered_sum(jnp.where(head_set, axis_error ** 2, 0.0))
        / jnp.maximum(ordered_sum(jnp.where(head_set, ex_abs ** 2, 0.0)),
                      1.0e-60))
    max_abs_by_axis_dev = jnp.max(axis_error.reshape(3, -1), axis=1)
    exact_max_by_axis_dev = jnp.max(ex_abs.reshape(3, -1), axis=1)
    delta_e = energies[:, :, None] - energies[:, None, :]
    occupation_difference = occupations[:, None, :] - occupations[:, :, None]
    transition = ((delta_e > 0.0) & (jnp.abs(occupation_difference) > tol))[None]
    exact_norm = jnp.sqrt(ordered_sum(jnp.where(transition, ex_abs ** 2, 0.0)))
    reconstructed_norm = jnp.sqrt(ordered_sum(jnp.where(transition, jnp.abs(reconstructed) ** 2, 0.0)))
    transition_error = jnp.sqrt(ordered_sum(jnp.where(transition, axis_error ** 2, 0.0)))
    overlap = ordered_sum(jnp.where(transition, jnp.conj(exact) * reconstructed, 0.0 + 0.0j))
    overlap = overlap / jnp.maximum(exact_norm * reconstructed_norm, jnp.asarray(1.0e-30))
    out6 = (
        head_set_rel, max_abs_by_axis_dev, exact_max_by_axis_dev,
        transition_error / jnp.maximum(exact_norm, 1.0e-30),
        jnp.real(overlap), jnp.imag(overlap),
    )
    if not include_entrywise:
        return out6
    idx = jnp.arange(nb, dtype=jnp.int32)
    diag = (idx[:, None] == idx[None, :])[None, None]
    return out6 + (
        jnp.max(axis_error),
        jnp.max(axis_error / jnp.maximum(ex_abs, float(atol))),
        jnp.max(jnp.where(diag, axis_error, 0.0)),
        jnp.max(jnp.where(~diag, axis_error, 0.0)),
        jnp.all(axis_error <= float(atol) + float(rtol) * ex_abs),
    )


def complete_velocity_validation(
    path: str | Path,
    *,
    mesh,
    kgrid,
    bvec_cart,
    energies_full,
    occupations_full,
    velocity_exact_cart,
    links_full,
    forward_neighbors,
    atol: float,
    rtol: float,
    scope_blocks=(),
    collapsed_position=None,
    head_nbands=None,
    group: str = "",
    io=None,
) -> dict[str, object]:
    """Run and stamp the finite-link DFT head-velocity gate.

    ``head_nbands`` (default: every band of the artifact) is the head's
    band set.  The links and the covariant derivative run on the whole
    (outer) artifact manifold; the gate judges the reconstruction on
    ``[0, head_nbands)`` only, which is the block the QSGW head consumes
    (:func:`gw.qsgw_head.load_parallel_transport_head`).  Bands between the
    head and the outer edge are a buffer: the outer edge's link collapse
    stays out of the head block.  The judged extent is stamped as
    ``velocity_validation_band_stop``.

    ``collapsed_position`` ``(3, nk, nb, nb)`` is required when ``kgrid``
    has a collapsed axis: there the reconstructed velocity is
    ``-i[Z_a, diag(E)]``, i.e. ``-i Z_mn (E_n - E_m)``, which tests the
    position operator (its vacuum branch cut included) against the exact
    ``p + i[r, V_NL]`` with no k stencil in the way.

    Both this producer-side gate and QSGW call
    :func:`common.parallel_transport.link_covariant_derivative`.
    The acceptance observable is the static occupied-to-empty head tensor,
    supplemented by the complex transition-velocity overlap so a conjugated
    link orientation cannot pass a phase-blind quadratic response.  Full
    matrix maxima and leading blocks remain diagnostics: high empty-empty
    crossings do not enter an insulating head and cannot veto its artifact.
    """
    try:
        from gw.qsgw_head import (
            head_s_tensor_sharded,
            reduced_covector_to_cartesian,
        )
    except (ImportError, AttributeError) as exc:
        raise RuntimeError(
            "parallel-transport validation requires "
            "gw.qsgw_head.head_s_tensor_sharded and "
            "reduced_covector_to_cartesian") from exc

    energies = jnp.asarray(energies_full)
    occupations = jnp.asarray(occupations_full)
    exact = jnp.asarray(velocity_exact_cart)
    links = jnp.asarray(links_full)
    grid = tuple(int(x) for x in kgrid)
    reciprocal = np.asarray(bvec_cart, dtype=np.float64)
    if energies.ndim != 2:
        raise ValueError(
            f"energies_full must be (nk, nb); got {energies.shape}")
    nk, nb = int(energies.shape[0]), int(energies.shape[1])
    if tuple(occupations.shape) != (nk, nb):
        raise ValueError(
            f"occupations shape {occupations.shape} does not match energies "
            f"{energies.shape}")
    if tuple(exact.shape) != (3, nk, nb, nb):
        raise ValueError(
            f"exact velocity must be (3,{nk},{nb},{nb}); got {exact.shape}")
    stencil = link_stencil(grid, reciprocal)
    nd = stencil.ndir
    if tuple(links.shape) != (nd, nk, nb, nb):
        raise ValueError(
            f"links_full must be ({nd}, {nk}, {nb}, {nb}); got "
            f"{tuple(links.shape)}")
    plus = np.asarray(forward_neighbors, dtype=np.int64)
    if plus.shape != (nk, nd):
        raise ValueError(
            f"forward_neighbors must be ({nk}, {nd}); got {plus.shape}")
    from distrib_la import cuda_lhs_jit
    band_matmul, band_matmul_adj = _pt_face_matmuls(mesh, nb)
    dag_fn = partial(_sharded_dagger, mesh=mesh)
    block_sharding = NamedSharding(mesh, P(None, None, "x", "y"))
    orders = link_stencil_orders(grid)

    @cuda_lhs_jit(mesh, out_shardings=block_sharding)
    def _covariant_velocity_cart(e_k, lnks, pos):
        red = link_covariant_derivative_diagonal(
            e_k, lnks, plus, stencil, mesh=mesh, band_matmul=band_matmul,
            band_matmul_adj=band_matmul_adj, collapsed_position=pos,
            dagger_fn=dag_fn)
        return reduced_covector_to_cartesian(red, reciprocal)

    reconstructed = _covariant_velocity_cart(
        energies.astype(links.real.dtype), links, collapsed_position)
    outer_reconstructed = reconstructed
    judged = int(nb if head_nbands is None else head_nbands)
    if not 0 < judged <= nb:
        raise ValueError(f"head_nbands={judged} outside the artifact's {nb} bands")
    if judged < nb:
        # The head block only: rows and columns past the head are zeroed inside
        # a cached 2D shard_map (no replicated (nb, nb) bool mask).
        reconstructed = _zero_past_judged_sharded(reconstructed, judged, mesh=mesh)
        exact = _zero_past_judged_sharded(exact, judged, mesh=mesh)

    # Lazily evaluate entrywise, head_velocity_set, transition, and per-axis
    # metrics in ONE cached shard_map pass (zero replicated np.eye(nb) or
    # (nk, nb, nb) mask allocations, and one single device_get sync).
    (head_set_rel_h, max_abs_by_axis_h, exact_max_by_axis_h,
     trans_rel_h, overlap_re_h, overlap_im_h,
     max_abs_h, max_rel_h, max_diag_h, max_off_h, entry_passed_h) = jax.device_get(
        _sharded_velocity_validation_stats(
            reconstructed, exact, energies, occupations,
            mesh=mesh, tol=1.0e-10,
            include_entrywise=True, atol=float(atol), rtol=float(rtol)))
    metrics: dict[str, object] = {
        "passed": bool(entry_passed_h),
        "atol": float(atol),
        "rtol": float(rtol),
        "max_abs": float(max_abs_h),
        "max_rel": float(max_rel_h),
        "max_abs_diagonal": float(max_diag_h),
        "max_abs_offdiagonal": float(max_off_h),
        "band_stop": judged,
        "entrywise_passed": bool(entry_passed_h),
        "stencil_orders": tuple(int(o) for o in orders),
        "link_directions": int(stencil.ndir),
        "head_set_relative_l2": float(head_set_rel_h),
        "max_abs_by_axis": tuple(float(v) for v in max_abs_by_axis_h),
        "exact_max_abs_by_axis": tuple(float(v) for v in exact_max_by_axis_h),
        "transition_relative_l2": float(trans_rel_h),
        "transition_overlap_real": float(overlap_re_h),
        "transition_overlap_imag": float(overlap_im_h),
    }
    for name, value in zip("xyz", metrics["max_abs_by_axis"]):
        metrics[f"max_abs_axis_{name}"] = float(value)

    response_kwargs = dict(
        mesh=mesh,
        nb_logical=nb,
        cell_volume=1.0,
        nk_tot=nk,
        nspin=1,
        nspinor=1,
        eta_ry=0.0,
    )
    exact_response = head_s_tensor_sharded(
        exact, energies, occupations, jnp.asarray([0.0 + 0.0j]),
        **response_kwargs)[0]
    reconstructed_response = head_s_tensor_sharded(
        reconstructed, energies, occupations,
        jnp.asarray([0.0 + 0.0j]), **response_kwargs)[0]
    response_norm = jnp.linalg.norm(exact_response)
    response_relative = (
        jnp.linalg.norm(reconstructed_response - exact_response)
        / jnp.maximum(response_norm, 1.0e-30))
    exact_trace = jnp.real(jnp.trace(exact_response))
    safe_exact_trace = jnp.where(
        jnp.abs(exact_trace) > 1.0e-30,
        exact_trace,
        jnp.asarray(1.0e-30, dtype=exact_trace.dtype),
    )
    response_trace_ratio = (
        jnp.real(jnp.trace(reconstructed_response)) / safe_exact_trace)
    diag_ratio_dev = (
        jnp.real(jnp.diagonal(reconstructed_response))
        / jnp.where(jnp.abs(jnp.real(jnp.diagonal(exact_response))) > 1.0e-30,
                    jnp.real(jnp.diagonal(exact_response)), 1.0e-30))
    response_rel_h, trace_ratio_h, diag_ratio = jax.device_get((
        response_relative, response_trace_ratio, diag_ratio_dev))
    metrics["head_response_relative_frobenius"] = float(response_rel_h)
    metrics["head_response_trace_ratio"] = float(trace_ratio_h)
    # Per Cartesian axis, the diagonal head component reconstructed over
    # exact (diagnostic): which axis's rule the Frobenius gate is failing on.
    metrics["head_response_ratio_by_axis"] = tuple(
        float(v) for v in diag_ratio)
    metrics["passed"] = bool(
        np.isfinite(metrics["head_response_relative_frobenius"])
        and np.isfinite(metrics["transition_overlap_real"])
        and metrics["head_response_relative_frobenius"] <= float(rtol)
        and metrics["transition_overlap_real"] >= 1.0 - float(rtol)
    )

    blocks = tuple(int(m) for m in scope_blocks if 0 < int(m) <= nb)
    rule = {COLLAPSED_AXIS: "position", 2: "order-2", 4: "order-4"}
    log.debug("  finite-link velocity rule per axis: "
              + ", ".join(
                  f"{a}={rule[o]} (max|dv|={e:.3e} of {x:.3e}, head "
                  f"S_{a}{a} reconstructed/exact {r:.4f})"
                  for a, o, e, x, r in zip(
                      "xyz", metrics["stencil_orders"],
                      metrics["max_abs_by_axis"],
                      metrics["exact_max_abs_by_axis"],
                      metrics["head_response_ratio_by_axis"])))
    if blocks and log.isEnabledFor(logging.DEBUG):
        metrics["blocks"] = _block_scoped_metrics(
            outer_reconstructed, jnp.asarray(velocity_exact_cart), blocks,
            atol=float(atol), rtol=float(rtol))
        log.debug(f"  finite-link velocity diagnostics (nb={nb}, nk={nk})")
        log.debug("   bands  max_abs      diag         offdiag      rel_l2 gate")
        for row in metrics["blocks"]:
            log.debug(f"   1..{row['bands']:<4d} {row['max_abs']:.6e}  "
                      f"{row['max_abs_diagonal']:.4e}  "
                      f"{row['max_abs_offdiagonal']:.4e}  "
                      f"{str(row['passed']):>5s}")
    write_velocity_validation(path, mesh=mesh, metrics=metrics, group=group, io=io)
    if not metrics["passed"]:
        # A warning, never a refusal or a drop: the link error is a
        # k-convergence measure.  The QSGW head serves D_k DeltaH from these
        # links and logs rel_err x |D_k DeltaH|/|v_DFT| at every map
        # (gw.qsgw_head.link_correction_bound).
        log.warning(
            "finite-link DFT velocity reconstruction above rtol "
            "(the k grid is underconverged for the links; the artifact is "
            "written and the SC head serves its Sigma term from it): "
            f"head_response_relative_frobenius="
            f"{metrics['head_response_relative_frobenius']:.6e}, "
            f"transition_overlap="
            f"{metrics['transition_overlap_real']:+.6e}"
            f"{metrics['transition_overlap_imag']:+.6e}j, "
            f"required response <= {float(rtol):.6e} and overlap real >= "
            f"{1.0 - float(rtol):.6e}; full-matrix diagnostic max_abs="
            f"{metrics['max_abs']:.6e}; per Cartesian axis (rule, max|dv| of "
            "max|v|, head S_aa reconstructed/exact): "
            + ", ".join(
                f"{a}={ {COLLAPSED_AXIS: 'position', 2: 'order-2', 4: 'order-4'}[o] }"
                f" {e:.3e} of {x:.3e}, {r:.4f}"
                for a, o, e, x, r in zip(
                    "xyz", metrics["stencil_orders"],
                    metrics["max_abs_by_axis"],
                    metrics["exact_max_abs_by_axis"],
                    metrics["head_response_ratio_by_axis"]))
            + f"; head-set relative L2 "
            f"{metrics['head_set_relative_l2']:.3e}",
            extra=log_message(
                "finite_link_velocity_above_rtol",
                found=("head response (relative Frobenius)",
                       f"{metrics['head_response_relative_frobenius']:.6e}"),
                needs=f"at most {float(rtol):.6e}",
                fix="a denser k grid; the artifact is written and used as is"))
    return metrics


def stored_link_steps(io) -> np.ndarray:
    """The ``(nd, 3)`` link steps an artifact stores (``source_steps``)."""
    return np.asarray(io.read_slab(
        "source_steps", partition_spec=P(None, None), as_numpy=True),
        dtype=np.int32).reshape(-1, 3)


def _io_has_minimal_orbits(io) -> bool:
    try:
        return bool(int(io.read_small("links_minimal_orbits", dtype=np.int32)))
    except (KeyError, RuntimeError, OSError, ValueError):
        return False


def _scoped_pt_io(io, group: str):
    grp = str(group or "").strip("/")
    if not grp or getattr(io, "group", "") == grp:
        return io
    return io.scoped(grp)


_PT_DS_CACHE: dict[tuple, frozenset[str]] = {}


def invalidate_pt_dataset_cache(path=None) -> None:
    """Clear stat-keyed PT group dataset-membership cache."""
    if path is None:
        _PT_DS_CACHE.clear()
        return
    raw = os.fspath(path)
    targets = {raw, os.path.abspath(raw)}
    try:
        targets.add(os.path.realpath(raw))
    except OSError:
        pass
    for k in [k for k in _PT_DS_CACHE if k[0] in targets]:
        _PT_DS_CACHE.pop(k, None)


def _pt_group_datasets_ro(io, mesh) -> frozenset[str] | None:
    """Stat-cached rank-0 list of dataset names in ``io.group`` (read-only mode).

    Avoids calling C++ PHDF5 ``H5Dopen`` on absent optional metadata datasets
    in legacy ``parallel_transport.h5`` files (which otherwise prints noisy
    ``HDF5-DIAG`` stderr traces on every rank).
    """
    if getattr(io, "mode", "r") != "r":
        return None
    path = os.path.abspath(str(io.path))
    grp = str(getattr(io, "group", "") or "").strip("/")
    try:
        st = os.stat(path)
        key = (path, grp, int(st.st_mtime_ns), int(st.st_size), int(st.st_ino))
    except OSError:
        return None
    hit = _PT_DS_CACHE.get(key)
    if hit is not None:
        return hit
    from .commit_state import open_h5_settled, rank0_read_payload

    def _scan_r0():
        import h5py
        try:
            with open_h5_settled(path, "r") as f:
                node = f[grp] if grp else f
                if not isinstance(node, h5py.Group):
                    return []
                return [
                    str(k) for k in node.keys()
                    if isinstance(node[k], h5py.Dataset)
                ]
        except (OSError, KeyError):
            return []

    names = frozenset(
        rank0_read_payload(path, stage="pt.group_ds_scan", read=_scan_r0, mesh=mesh) or ()
    )
    _PT_DS_CACHE[key] = names
    return names


def _read_small_int_opt(
    io,
    name: str,
    default: int = 0,
    *,
    present_names: frozenset[str] | None = None,
) -> int:
    if present_names is not None and name not in present_names:
        return int(default)
    try:
        arr = np.asarray(io.read_small(name, dtype=np.int32)).reshape(-1)
        return int(arr[0]) if arr.size else int(default)
    except (KeyError, RuntimeError, OSError, ValueError):
        return int(default)


def load_parallel_transport_tensor(
    io,
    dataset_name: str,
    *,
    mesh,
    nk: int,
    nb_storage: int,
    nb_logical: int | None = None,
    sym=None,
    group: str = "",
):
    """Read a ``(3, nk, nb_storage, nb_storage)`` full-BZ PT tensor through SlabIO.

    Transparently handles:
    1. ``velocity_dft_cart`` delegated to ``/dipole/dipole_cart`` in ``onebody.h5``
       (``velocity_dft_from_dipole == 1``), reading only ``[0:nb_logical, 0:nb_logical]``
       and unfolding IBZ -> full BZ on device;
    2. IBZ-stored ``velocity_dft_cart``, ``velocity_kinetic_cart``, and
       ``collapsed_position_reduced`` (``pt_k_storage_ibz == 1`` /
       ``pt_pos_k_storage_ibz == 1``), unfolding on device via
       :func:`file_io.dipole.unfold_dipole_polar_sharded`;
    3. Legacy full-BZ datasets (100% backward-compatible).
    """
    del sym
    from .dipole import DIPOLE_DATASET, unfold_dipole_polar_sharded

    eff_io = _scoped_pt_io(io, group)
    eff_mesh = mesh if mesh is not None else eff_io.mesh
    present = _pt_group_datasets_ro(eff_io, eff_mesh)
    b_start = _read_small_int_opt(eff_io, "band_start", 0, present_names=present)
    if nb_logical is not None:
        nb_log = int(nb_logical)
    else:
        b_stop = _read_small_int_opt(
            eff_io, "band_stop", b_start + int(nb_storage), present_names=present,
        )
        nb_log = max(0, int(b_stop) - int(b_start))
    nb_log = min(int(nb_log), int(nb_storage))

    # 1. Delegated velocity_dft_cart -> /dipole/dipole_cart in same onebody.h5
    if (dataset_name == VELOCITY_DFT_DATASET
            and _read_small_int_opt(
                eff_io, "velocity_dft_from_dipole", 0, present_names=present,
            ) == 1):
        dip_io = eff_io.root_scoped("dipole")
        pt_ibz = _read_small_int_opt(
            eff_io, "pt_k_storage_ibz", 0, present_names=present,
        ) == 1
        if pt_ibz:
            nrk = _read_small_int_opt(eff_io, "pt_nrk", int(nk), present_names=present)
            irr = np.asarray(
                eff_io.read_small("pt_star_irr_idx_k", dtype=np.int32), dtype=np.int32,
            )
            anti = np.asarray(
                eff_io.read_small("pt_star_is_anti_k", dtype=np.int32), dtype=np.bool_,
            )
            rot = np.asarray(
                eff_io.read_small("pt_star_rot_cart_k", dtype=np.float64), dtype=np.float64,
            )
            raw = dip_io.read_slab(
                DIPOLE_DATASET,
                shape=(3, int(nrk), int(nb_storage), int(nb_storage)),
                offset=(0, 0, int(b_start), int(b_start)),
                valid_shape=(3, int(nrk), int(nb_log), int(nb_log)),
                partition_spec=P(None, None, "x", "y"),
                dtype=np.complex128,
            )
            out = unfold_dipole_polar_sharded(
                raw, irr_idx=irr, is_anti=anti, rot_cart=rot, mesh=eff_mesh,
            )
            if out is not raw and isinstance(raw, jax.Array) and not raw.is_deleted():
                raw.delete()
            return out
        return dip_io.read_slab(
            DIPOLE_DATASET,
            shape=(3, int(nk), int(nb_storage), int(nb_storage)),
            offset=(0, 0, int(b_start), int(b_start)),
            valid_shape=(3, int(nk), int(nb_log), int(nb_log)),
            partition_spec=P(None, None, "x", "y"),
            dtype=np.complex128,
        )

    # 2. IBZ-stored polar time-odd velocity tensors in /parallel_transport
    if (dataset_name in (VELOCITY_DFT_DATASET, VELOCITY_KINETIC_DATASET)
            and _read_small_int_opt(
                eff_io, "pt_k_storage_ibz", 0, present_names=present,
            ) == 1):
        nrk = _read_small_int_opt(eff_io, "pt_nrk", int(nk), present_names=present)
        if eff_io.mode != "r" and nb_logical is not None:
            eff_io.create_dataset(
                dataset_name,
                shape=(3, int(nrk), int(nb_logical), int(nb_logical)),
                dtype=np.complex128,
            )
        raw = eff_io.read_slab(
            dataset_name,
            shape=(3, int(nrk), int(nb_storage), int(nb_storage)),
            offset=(0, 0, 0, 0),
            valid_shape=(3, int(nrk), int(nb_log), int(nb_log)),
            partition_spec=P(None, None, "x", "y"),
        )
        irr = np.asarray(
            eff_io.read_small("pt_star_irr_idx_k", dtype=np.int32), dtype=np.int32,
        )
        anti = np.asarray(
            eff_io.read_small("pt_star_is_anti_k", dtype=np.int32), dtype=np.bool_,
        )
        rot = np.asarray(
            eff_io.read_small("pt_star_rot_cart_k", dtype=np.float64), dtype=np.float64,
        )
        out = unfold_dipole_polar_sharded(
            raw, irr_idx=irr, is_anti=anti, rot_cart=rot, mesh=eff_mesh,
        )
        if out is not raw and isinstance(raw, jax.Array) and not raw.is_deleted():
            raw.delete()
        return out

    # 3. IBZ-stored collapsed-axis position operator in /parallel_transport
    if (dataset_name == COLLAPSED_POSITION_DATASET
            and _read_small_int_opt(
                eff_io, "pt_pos_k_storage_ibz", 0, present_names=present,
            ) == 1):
        nrk = _read_small_int_opt(eff_io, "pt_nrk", int(nk), present_names=present)
        if eff_io.mode != "r" and nb_logical is not None:
            eff_io.create_dataset(
                dataset_name,
                shape=(3, int(nrk), int(nb_logical), int(nb_logical)),
                dtype=np.complex128,
            )
        raw = eff_io.read_slab(
            dataset_name,
            shape=(3, int(nrk), int(nb_storage), int(nb_storage)),
            offset=(0, 0, 0, 0),
            valid_shape=(3, int(nrk), int(nb_log), int(nb_log)),
            partition_spec=P(None, None, "x", "y"),
        )
        irr = np.asarray(
            eff_io.read_small("pt_star_irr_idx_k", dtype=np.int32), dtype=np.int32,
        )
        anti = np.asarray(
            eff_io.read_small("pt_star_is_anti_k", dtype=np.int32), dtype=np.bool_,
        )
        rot_pos = np.asarray(
            eff_io.read_small("pt_star_rot_pos_k", dtype=np.float64), dtype=np.float64,
        )
        out = unfold_dipole_polar_sharded(
            raw, irr_idx=irr, is_anti=anti, rot_cart=rot_pos, mesh=eff_mesh,
        )
        if out is not raw and isinstance(raw, jax.Array) and not raw.is_deleted():
            raw.delete()
        return out

    # 4. Legacy full-BZ tensor directly in /parallel_transport
    if eff_io.mode != "r" and nb_logical is not None:
        eff_io.create_dataset(
            dataset_name, shape=(3, int(nk), int(nb_logical), int(nb_logical)),
            dtype=np.complex128)
    return eff_io.read_slab(
        dataset_name,
        shape=(3, int(nk), int(nb_storage), int(nb_storage)),
        partition_spec=P(None, None, "x", "y"))


def load_full_bz_links(
    io,
    *,
    mesh,
    nk: int,
    nb_storage: int,
    nb_logical: int,
    nd: int | None = None,
    group: str = "",
):
    """Read the stored links and return them as ``(nd, nk, nb, nb)``.

    Supports minimal directed-edge orbits (``links_minimal_orbits == 1``, A5a)
    and full-BZ unreduced links (``n_source == nk``).
    """
    io = _scoped_pt_io(io, group)
    block_spec = P(None, None, "x", "y")
    source_full = np.asarray(io.read_slab(
        "source_full_ids", partition_spec=P(None), as_numpy=True))
    n_source = int(source_full.size)
    n_dir = int(stored_link_steps(io).shape[0]) if nd is None else int(nd)
    nb = int(nb_logical)
    if not 0 < nb <= int(nb_storage):
        raise ValueError(
            f"logical link manifold {nb} outside storage {nb_storage}")

    if _io_has_minimal_orbits(io):
        stored = io.read_slab(
            LINKS_DATASET, shape=(n_source, 1, nb_storage, nb_storage),
            partition_spec=block_spec)
        orbit_idx = np.asarray(io.read_slab(
            "directed_edge_source_row", shape=(nk, n_dir),
            partition_spec=P(None, None), as_numpy=True), dtype=np.int32)
        antiunitary = np.asarray(io.read_slab(
            "directed_edge_antiunitary", shape=(nk, n_dir),
            partition_spec=P(None, None), as_numpy=True), dtype=bool)
        reverse = np.asarray(io.read_slab(
            "directed_edge_reverse", shape=(nk, n_dir),
            partition_spec=P(None, None), as_numpy=True), dtype=bool)
        edge_phase = np.asarray(io.read_slab(
            "directed_edge_phase", shape=(nk, n_dir),
            partition_spec=P(None, None), as_numpy=True), dtype=np.complex128)
        sew_left_id = np.asarray(io.read_slab(
            "directed_edge_sew_start_id", shape=(nk, n_dir),
            partition_spec=P(None, None), as_numpy=True), dtype=np.int32)
        sew_right_id = np.asarray(io.read_slab(
            "directed_edge_sew_end_id", shape=(nk, n_dir),
            partition_spec=P(None, None), as_numpy=True), dtype=np.int32)
        n_sew = int(io.read_small("sew_count", dtype=np.int32))
        if n_sew > 0:
            sew_diag = np.asarray(io.read_slab(
                "sew_diag", shape=(n_sew, nb),
                partition_spec=P(None, None), as_numpy=True), dtype=np.complex128)
        else:
            sew_diag = np.zeros((0, nb), dtype=np.complex128)
        sew_block_meta = np.asarray(io.read_slab(
            "sew_block_meta", partition_spec=P(None, None),
            as_numpy=True), dtype=np.int32).reshape(-1, 3)
        sew_block_data = np.asarray(io.read_slab(
            "sew_block_data", partition_spec=P(None),
            as_numpy=True), dtype=np.complex128).reshape(-1)
        sewing = {
            "edge_phase": edge_phase,
            "sew_left_id": sew_left_id,
            "sew_right_id": sew_right_id,
            "sew_diag": sew_diag,
            "sew_block_meta": sew_block_meta,
            "sew_block_data": sew_block_data,
        }
        unfolded = _unfold_minimal_orbit_links(
            stored, mesh=mesh, nb_logical=nb,
            orbit_idx=orbit_idx, reverse=reverse, antiunitary=antiunitary,
            sewing=sewing)
        links = _moveaxis_k_dir_fn(mesh)(unfolded)
    else:
        if n_source != nk:
            raise ValueError(
                f"unreduced link storage must cover the full BZ; got "
                f"{n_source} source rows for nk={nk}")
        stored = io.read_slab(
            LINKS_DATASET, shape=(n_source, n_dir, nb_storage, nb_storage),
            partition_spec=block_spec)
        links = jnp.moveaxis(stored, 1, 0)

    if int(nb_storage) > nb:
        links = _add_pad_identity_links(links, nb, mesh)
    return links


def load_link_singular_values(io, *, nb_logical: int, group: str = "") -> np.ndarray:
    """Read the per-source-edge link overlap singular values."""
    io = _scoped_pt_io(io, group)
    nb = int(nb_logical)
    source_full = np.asarray(io.read_slab(
        "source_full_ids", partition_spec=P(None), as_numpy=True))
    n_source = int(source_full.size)
    n_dir_store = 1 if _io_has_minimal_orbits(io) else int(stored_link_steps(io).shape[0])
    values = io.read_slab(
        SINGULAR_VALUES_DATASET,
        shape=(n_source, n_dir_store, nb),
        partition_spec=P(None, None, None), as_numpy=True)
    return np.asarray(values, dtype=np.float64)


def validate_parallel_transport_artifact(
    path: str | Path,
    *,
    mesh,
    kgrid,
    bvec_cart,
    nbands: int,
    atol: float,
    rtol: float,
    scope_blocks=None,
    head_nbands=None,
    preloaded_links_state=None,
    preloaded_energies=None,
    preloaded_occupations=None,
    preloaded_velocity=None,
    group: str = "",
    io=None,
) -> dict[str, object]:
    """Read any non-preloaded artifact tensors through SlabIO and run the mandatory gate."""
    from .onebody import detect_slab_group

    eff_group = str(group or "").strip("/")
    if not eff_group:
        eff_group = detect_slab_group(path, "parallel_transport", mesh=mesh)
    nb = int(nbands)
    nb_storage = band_storage_extent(mesh, nb)
    grid = tuple(int(x) for x in kgrid)
    nk = int(np.prod(grid))
    need_velocity = preloaded_velocity is None
    need_tables = (preloaded_energies is None or preloaded_occupations is None)
    need_links = preloaded_links_state is None
    if need_velocity or need_tables or need_links:
        with SlabIO(str(path), mode="r", mesh=mesh, group=eff_group) as rio:
            if need_velocity:
                velocity = load_parallel_transport_tensor(
                    rio, VELOCITY_DFT_DATASET, mesh=mesh, nk=nk,
                    nb_storage=nb_storage)
            else:
                velocity = preloaded_velocity
            if need_tables:
                energies = rio.read_slab(
                    ENERGIES_DATASET,
                    shape=(nk, nb_storage),
                    partition_spec=P(None, ("x", "y")))
                occupations = rio.read_slab(
                    OCCUPATIONS_DATASET,
                    shape=(nk, nb_storage),
                    partition_spec=P(None, ("x", "y")))
            else:
                energies = preloaded_energies
                occupations = preloaded_occupations
            if need_links:
                nd = int(stored_link_steps(rio).shape[0])
                forward_neighbors = np.asarray(rio.read_slab(
                    "full_forward_neighbors",
                    shape=(nk, nd),
                    partition_spec=P(None, None), as_numpy=True), dtype=np.int64)
                links = load_full_bz_links(
                    rio, mesh=mesh, nk=nk, nb_storage=nb_storage,
                    nb_logical=nb, nd=nd)
                collapsed_position = None
                if collapsed_axes(grid):
                    collapsed_position = load_parallel_transport_tensor(
                        rio, COLLAPSED_POSITION_DATASET, mesh=mesh, nk=nk,
                        nb_storage=nb_storage)
            else:
                links, forward_neighbors, collapsed_position = preloaded_links_state
    else:
        velocity = preloaded_velocity
        energies = preloaded_energies
        occupations = preloaded_occupations
        links, forward_neighbors, collapsed_position = preloaded_links_state
    if nb <= 0 or nb > int(np.shape(energies)[1]):
        raise ValueError(
            f"nbands={nb} outside SlabIO energy extent {np.shape(energies)[1]}")
    if scope_blocks is None:
        scope_blocks = (
            tuple(range(8, nb, 8)) + (nb,)
            if log.isEnabledFor(logging.DEBUG) else ())
    return complete_velocity_validation(
        path, mesh=mesh, kgrid=grid, bvec_cart=bvec_cart,
        energies_full=energies,
        occupations_full=occupations,
        velocity_exact_cart=velocity,
        links_full=links,
        forward_neighbors=forward_neighbors,
        atol=float(atol), rtol=float(rtol), scope_blocks=scope_blocks,
        collapsed_position=collapsed_position, head_nbands=head_nbands,
        group=eff_group, io=io)


def _velocity_error_metrics(
    reconstructed,
    exact,
    *,
    atol: float,
    rtol: float,
) -> dict[str, object]:
    """Reduce all complex matrix entries to the mandatory gate metrics."""
    reconstructed = jnp.asarray(reconstructed)
    exact = jnp.asarray(exact)
    if reconstructed.shape != exact.shape:
        raise ValueError(
            f"reconstructed/exact shapes differ: {reconstructed.shape} "
            f"vs {exact.shape}")

    @jax.jit
    def _reduce(rec, ex):
        error = jnp.abs(rec - ex)
        ex_abs = jnp.abs(ex)
        scale = jnp.maximum(ex_abs, float(atol))
        relative = error / scale
        idx = jnp.arange(ex.shape[-1], dtype=jnp.int32)
        diagonal = (idx[:, None] == idx[None, :])[None, None]
        return (
            jnp.max(error),
            jnp.max(relative),
            jnp.max(jnp.where(diagonal, error, 0.0)),
            jnp.max(jnp.where(~diagonal, error, 0.0)),
            jnp.all(error <= float(atol) + float(rtol) * ex_abs),
        )

    max_abs_h, max_rel_h, max_diag_h, max_off_h, passed_h = jax.device_get(
        _reduce(reconstructed, exact))
    return {
        "passed": bool(passed_h),
        "atol": float(atol),
        "rtol": float(rtol),
        "max_abs": float(max_abs_h),
        "max_rel": float(max_rel_h),
        "max_abs_diagonal": float(max_diag_h),
        "max_abs_offdiagonal": float(max_off_h),
    }


@partial(jax.jit, static_argnames=("blocks", "q_tile"))
def _block_scoped_reductions(reconstructed, exact, *, blocks, atol, rtol,
                             q_tile=64):
    """Reduce leading-band diagnostics without a full error-array lifetime.

    The two resident operators retain their all-P band-face layout. Only a
    bounded q panel enters the elementwise arithmetic; band masks preserve
    the carrier layout instead of slicing a smaller, potentially unaligned
    band face. The final panel overlaps its predecessor when nk is ragged:
    max/all are idempotent, so that overlap does not change any statistic.
    """
    nk, nb = int(exact.shape[1]), int(exact.shape[-1])
    width = min(int(q_tile), nk)
    n_panels = (nk + width - 1) // width
    band = jnp.arange(nb)
    diagonal = (band[:, None] == band[None, :])[None, None]
    masks = tuple(((band[:, None] < m) & (band[None, :] < m))[None, None]
                  for m in blocks)
    zeros = jnp.zeros((len(blocks),), dtype=exact.real.dtype)
    initial = (zeros, zeros, zeros, zeros,
               jnp.ones((len(blocks),), dtype=jnp.bool_))

    def panel(i, accumulated):
        start = jnp.minimum(i * width, nk - width)
        reference = jax.lax.dynamic_slice_in_dim(exact, start, width, axis=1)
        estimate = jax.lax.dynamic_slice_in_dim(
            reconstructed, start, width, axis=1)
        error = jnp.abs(estimate - reference)
        magnitude = jnp.abs(reference)
        maximum, diag_maximum, off_maximum, relative, passed = [], [], [], [], []
        for mask in masks:
            maximum.append(jnp.max(jnp.where(mask, error, 0.0)))
            diag_maximum.append(jnp.max(jnp.where(mask & diagonal, error, 0.0)))
            off_maximum.append(jnp.max(jnp.where(mask & ~diagonal, error, 0.0)))
            relative.append(jnp.max(jnp.where(
                mask, error / jnp.maximum(magnitude, atol), 0.0)))
            passed.append(jnp.all(jnp.where(
                mask, error <= atol + rtol * magnitude, True)))
        current = tuple(jnp.stack(v) for v in
                        (maximum, diag_maximum, off_maximum, relative, passed))
        return tuple(jnp.maximum(old, new) for old, new in
                     zip(accumulated[:4], current[:4])) + (
                         accumulated[4] & current[4],)

    return jax.lax.fori_loop(0, n_panels, panel, initial)


def _block_scoped_metrics(
    reconstructed,
    exact,
    blocks,
    *,
    atol: float,
    rtol: float,
) -> list[dict[str, object]]:
    """Repeat the gate metrics on leading band sub-blocks.

    This is the scoping that separated "the connection is wrong" from "the
    band window is truncated" on the sodium artifact (claim 0183): the
    semicore rows never cross, so a block that is clean up to band 8 and
    jumps at band 9 names a band-crossing defect and nothing else.  It is a
    DIAGNOSTIC — the stamped verdict stays the full-window one.
    """
    blocks = tuple(int(m) for m in blocks)
    if not blocks:
        return []
    reduced = jax.device_get(_block_scoped_reductions(
        jnp.asarray(reconstructed), jnp.asarray(exact), blocks=blocks,
        atol=float(atol), rtol=float(rtol)))
    return [{
        "bands": m,
        "max_abs": float(reduced[0][i]),
        "max_abs_diagonal": float(reduced[1][i]),
        "max_abs_offdiagonal": float(reduced[2][i]),
        "max_rel": float(reduced[3][i]),
        "passed": bool(reduced[4][i]),
    } for i, m in enumerate(blocks)]


_VELOCITY_GATE_KEYS = (
    "atol", "rtol", "max_abs", "max_rel",
    "max_abs_diagonal", "max_abs_offdiagonal",
    "transition_relative_l2", "transition_overlap_real",
    "transition_overlap_imag", "head_response_relative_frobenius",
    "head_response_trace_ratio",
)
_VELOCITY_DIAGNOSTIC_KEYS = (
    "entrywise_passed", "head_set_relative_l2",
    "max_abs_axis_x", "max_abs_axis_y", "max_abs_axis_z",
)


def write_velocity_validation(
    path: str | Path,
    *,
    mesh,
    metrics: dict[str, object],
    group: str = "",
    io=None,
) -> None:
    """Stamp mandatory DFT reconstruction gate metrics through SlabIO."""
    required = set(_VELOCITY_GATE_KEYS) | {"passed"}
    missing = required.difference(metrics)
    if missing:
        raise ValueError(f"velocity validation metrics missing {sorted(missing)}")
    grp = str(group or "").strip("/")
    io_cm = (
        nullcontext(io.scoped(grp) if (grp and getattr(io, "group", "") != grp) else io)
        if io is not None
        else SlabIO(str(path), mode="a", mesh=mesh, group=grp)
    )
    with io_cm as active_io:
        active_io.write_attr("velocity_validation_complete", np.int32(1))
        active_io.write_attr(
            "velocity_validation_passed", np.int32(bool(metrics["passed"])))
        if "band_stop" in metrics:
            active_io.write_attr("velocity_validation_band_stop",
                                 np.int32(int(metrics["band_stop"])))
        for name in _VELOCITY_GATE_KEYS:
            active_io.write_attr(
                f"velocity_validation_{name}", np.float64(metrics[name]))
        for name in _VELOCITY_DIAGNOSTIC_KEYS:
            if name in metrics:
                active_io.write_attr(
                    f"velocity_validation_{name}", np.float64(metrics[name]))
        if grp:
            active_io.stamp_dataset_attrs("/", {"complete": np.int32(1), "velocity_only": False})
    if io is None:
        from .onebody import invalidate_onebody_cache
        invalidate_onebody_cache(path)


def pt_collapsed_position_rot_tables(sym, wfn) -> np.ndarray:
    """Build exact ``(nk_full, 3, 3)`` reduced-axis unfolding matrix for collapsed position.

    Because reduced coordinates obey ``Z = B r`` with ``r = B^{-1} Z``, a polar
    time-even Cartesian rotation ``R_even(k)`` transforms ``Z`` contravariantly
    by ``M_pos[k] = B R_even(k) B^{-1}`` restricted to collapsed axes ``a, b``.
    This is exact for all lattices (orthogonal 2D slabs, non-orthogonal 1D
    hexagonal wires, and 0D triclinic cells), reduces to ``diag(1_{a in axes})``
    for ``R = I``, and reproduces :func:`collapsed_axis_position_operators`
    bit-for-bit.
    """
    from ffi import _services
    _services.ensure_on_path()
    import symmetry_maps

    axes = list(collapsed_axes(wfn.kgrid))
    B = np.asarray(wfn.bvec, dtype=np.float64) * float(wfn.blat)
    nk = int(sym.nk_tot)
    mask = np.zeros(3, dtype=np.float64)
    for a in axes:
        mask[a] = 1.0
    if getattr(sym, "parent_k_domain", "ibz") == "full_bz":
        m_eye = np.diag(mask)
        return np.broadcast_to(m_eye[None, :, :], (nk, 3, 3)).copy()
    _, sidx, _ = symmetry_maps.star_wedge_tables(sym)
    rot_even = np.asarray(
        sym.cartesian_action(np.asarray(sidx, dtype=np.int32), axial=False, time_odd=False),
        dtype=np.float64,
    )
    B_inv = np.linalg.inv(B)
    m_full = np.einsum("ai,kij,jb->kab", B, rot_even, B_inv)
    m_pos = m_full * mask[None, :, None] * mask[None, None, :]
    return np.ascontiguousarray(m_pos, dtype=np.float64)


def collapsed_axis_position_operators_ibz(
    psi_G, *, wfn, sym, geom, gtab_file, emit=print,
    k_spec=None, wedge_labels=None,
):
    """``Z_a = <m| b_a . r |n>`` on the star/file wedge (IBZ) for collapsed k axes.

    Returns ``(position_wedge_kmajor, centers, rot_pos)`` where
    ``position_wedge_kmajor`` has shape ``(n_wedge, 3, nb_pad, nb_pad)`` at
    ``P(None, None, 'x', 'y')``, Hermitian on every collapsed axis and zero on
    stencil axes.
    """
    import common.timing as timing
    from common.mtxel_sweep import (axis_window_operator,
                                    collapsed_position_operator,
                                    sweep_matrix_elements)
    from symmetry_maps import star_wedge_rows
    from wfn_loader import IBZRows
    from common.parallel_transport import (
        COLLAPSED_CUT_DENSITY_MAX, COLLAPSED_CUT_PROBE_GAP_FRACTION,
        collapsed_axes, collapsed_axis_vacuum_gap)

    axes = list(collapsed_axes(wfn.kgrid))
    nb = int(geom.nb_logical)
    occ_all = np.asarray(wfn.occs)
    occ_all = (occ_all[0] if occ_all.ndim == 3 else occ_all)[:, :nb]
    n_psi_k = int(psi_G.shape[0])
    is_full = (getattr(sym, "parent_k_domain", "ibz") == "full_bz"
               or k_spec == "full_bz")
    if is_full:
        eff_kspec = "full_bz"
        occ = occ_all[np.asarray(sym.irr_idx_k, dtype=np.int64)]
    elif wedge_labels is not None:
        w_arr = np.asarray(wedge_labels, dtype=np.int32)
        eff_kspec = (k_spec if k_spec is not None
                     else IBZRows(tuple(int(r) for r in w_arr)))
        occ = occ_all[w_arr]
    else:
        s_labels, _ = star_wedge_rows(sym)
        if k_spec is None and n_psi_k == int(s_labels.size):
            w_arr = np.asarray(s_labels, dtype=np.int32)
            eff_kspec = IBZRows(tuple(int(r) for r in w_arr))
            occ = occ_all[w_arr]
        else:
            eff_kspec = "ibz" if k_spec is None else k_spec
            occ = occ_all

    centers = np.full(3, np.nan, dtype=np.float64)
    pos_slots: dict[int, jax.Array] = {}
    z_ref = None
    for axis in axes:
        cut, gap = collapsed_axis_vacuum_gap(wfn.atom_crys, axis)
        center = float(np.mod(cut + 0.5, 1.0))
        centers[axis] = center
        probe = COLLAPSED_CUT_PROBE_GAP_FRACTION * gap
        with timing.section("parallel_transport_position"):
            Z_file, window = sweep_matrix_elements(
                psi_G, operator=(
                    collapsed_position_operator(
                        geom, axis=axis, center=center),
                    axis_window_operator(
                        geom, axis=axis, center=cut, width=probe)),
                geom=geom, gvecs=gtab_file.gvecs, gmask=gtab_file.mask,
                box_index=wfn.box_index(k=eff_kspec),
                kvecs=np.asarray(gtab_file.kvecs))
            at_cut = np.real(np.asarray(jax.device_get(
                jnp.diagonal(window, axis1=-2, axis2=-1))))[:, :nb]
        del window
        occupied = float(np.sum(occ * at_cut) / max(np.sum(occ), 1e-30))
        k_max, n_max = np.unravel_index(int(np.argmax(at_cut)), at_cut.shape)
        emit(f"Collapsed k axis {'xyz'[axis]}: position operator "
             f"Z = <m| b . r |n>; largest vacuum gap {gap:.4f} of the cell, "
             f"branch cut at f = {cut:.6f}; density in the middle "
             f"{probe:.4f} of the cell around the cut: occupied bands "
             f"{occupied:.3e} of their charge (refused above "
             f"{COLLAPSED_CUT_DENSITY_MAX:.1e}), any window band max "
             f"{float(at_cut[k_max, n_max]):.3e} (band {int(n_max) + 1}, "
             f"IBZ k {int(k_max) + 1}); max|Z| = "
             f"{float(jax.device_get(jnp.max(jnp.abs(Z_file)))):.4f}")
        if not occupied <= COLLAPSED_CUT_DENSITY_MAX:
            raise ValueError(
                "GATE pt_collapsed_axis_cut_density: the branch cut of the "
                f"collapsed-axis position operator along {'xyz'[axis]} sits "
                f"at f = {cut:.6f} (centre of the largest vacuum gap, "
                f"{gap:.4f} of the cell), and the occupied bands carry "
                f"{occupied:.3e} of their charge within {probe / 2:.4f} of "
                f"it (limit {COLLAPSED_CUT_DENSITY_MAX:.1e}).  The position "
                "operator is wrong by 2 pi times that share.  Fix: more "
                "vacuum along this axis.")
        Z_herm = 0.5 * (Z_file + _sharded_dagger(Z_file, geom.mesh))
        pos_slots[axis] = Z_herm
        z_ref = Z_herm
    if z_ref is None:
        raise ValueError(
            f"kgrid {tuple(int(n) for n in wfn.kgrid)} has no collapsed axis")
    zeros = jnp.zeros_like(z_ref)
    pos_wedge = jnp.stack([pos_slots.get(a, zeros) for a in range(3)], axis=1)
    pos_wedge = jax.lax.with_sharding_constraint(
        pos_wedge, NamedSharding(geom.mesh, P(None, None, "x", "y")),
    )
    rot_pos = pt_collapsed_position_rot_tables(sym, wfn)
    return pos_wedge, centers, rot_pos


def collapsed_axis_position_operators(
    psi_G, *, wfn, sym, geom, gtab_file, emit=print,
    k_spec=None, wedge_labels=None,
):
    """``Z_a = <m| b_a . r |n>`` on the full BZ for every collapsed k axis.

    Accepts star-wedge, file-wedge, or full-BZ ``psi_G`` (matching ``gtab_file``)
    and unfolds polar time-even to the full BZ.
    """
    import common.timing as timing
    from common.mtxel_sweep import (axis_window_operator,
                                    collapsed_position_operator,
                                    sweep_matrix_elements)
    from symmetry_maps import star_wedge_rows, unfold_vector
    from wfn_loader import IBZRows
    from common.parallel_transport import (
        COLLAPSED_CUT_DENSITY_MAX, COLLAPSED_CUT_PROBE_GAP_FRACTION,
        collapsed_axes, collapsed_axis_vacuum_gap)

    axes = list(collapsed_axes(wfn.kgrid))
    nb = int(geom.nb_logical)
    B = np.asarray(wfn.bvec, dtype=np.float64) * float(wfn.blat)
    occ_all = np.asarray(wfn.occs)
    occ_all = (occ_all[0] if occ_all.ndim == 3 else occ_all)[:, :nb]
    n_psi_k = int(psi_G.shape[0])
    is_full = (getattr(sym, "parent_k_domain", "ibz") == "full_bz"
               or k_spec == "full_bz")
    if is_full:
        eff_kspec = "full_bz"
        occ = occ_all[np.asarray(sym.irr_idx_k, dtype=np.int64)]
    elif wedge_labels is not None:
        w_arr = np.asarray(wedge_labels, dtype=np.int32)
        eff_kspec = (k_spec if k_spec is not None
                     else IBZRows(tuple(int(r) for r in w_arr)))
        occ = occ_all[w_arr]
    else:
        s_labels, _ = star_wedge_rows(sym)
        if n_psi_k == int(s_labels.size) and n_psi_k != int(sym.nk_red):
            w_arr = s_labels
            eff_kspec = IBZRows(tuple(int(r) for r in w_arr))
            occ = occ_all[w_arr]
        else:
            w_arr = None
            eff_kspec = "ibz" if k_spec is None else k_spec
            occ = occ_all

    centers = np.full(3, np.nan, dtype=np.float64)
    bhat = {a: jnp.asarray(B[a] / np.linalg.norm(B[a])) for a in axes}
    Z_vec_wedge = None
    for axis in axes:
        cut, gap = collapsed_axis_vacuum_gap(wfn.atom_crys, axis)
        center = float(np.mod(cut + 0.5, 1.0))
        centers[axis] = center
        probe = COLLAPSED_CUT_PROBE_GAP_FRACTION * gap
        with timing.section("parallel_transport_position"):
            Z_file, window = sweep_matrix_elements(
                psi_G, operator=(
                    collapsed_position_operator(
                        geom, axis=axis, center=center),
                    axis_window_operator(
                        geom, axis=axis, center=cut, width=probe)),
                geom=geom, gvecs=gtab_file.gvecs, gmask=gtab_file.mask,
                box_index=wfn.box_index(k=eff_kspec),
                kvecs=np.asarray(gtab_file.kvecs))
            at_cut = np.real(np.asarray(jax.device_get(
                jnp.diagonal(window, axis1=-2, axis2=-1))))[:, :nb]
        del window
        occupied = float(np.sum(occ * at_cut) / max(np.sum(occ), 1e-30))
        k_max, n_max = np.unravel_index(int(np.argmax(at_cut)), at_cut.shape)
        emit(f"Collapsed k axis {'xyz'[axis]}: position operator "
             f"Z = <m| b . r |n>; largest vacuum gap {gap:.4f} of the cell, "
             f"branch cut at f = {cut:.6f}; density in the middle "
             f"{probe:.4f} of the cell around the cut: occupied bands "
             f"{occupied:.3e} of their charge (refused above "
             f"{COLLAPSED_CUT_DENSITY_MAX:.1e}), any window band max "
             f"{float(at_cut[k_max, n_max]):.3e} (band {int(n_max) + 1}, "
             f"IBZ k {int(k_max) + 1}); max|Z| = "
             f"{float(jax.device_get(jnp.max(jnp.abs(Z_file)))):.4f}")
        if not occupied <= COLLAPSED_CUT_DENSITY_MAX:
            raise ValueError(
                "GATE pt_collapsed_axis_cut_density: the branch cut of the "
                f"collapsed-axis position operator along {'xyz'[axis]} sits "
                f"at f = {cut:.6f} (centre of the largest vacuum gap, "
                f"{gap:.4f} of the cell), and the occupied bands carry "
                f"{occupied:.3e} of their charge within {probe / 2:.4f} of "
                f"it (limit {COLLAPSED_CUT_DENSITY_MAX:.1e}).  The position "
                "operator is wrong by 2 pi times that share.  Fix: more "
                "vacuum along this axis.")
        term = Z_file[:, None, :, :] * bhat[axis][None, :, None, None]
        Z_vec_wedge = term if Z_vec_wedge is None else Z_vec_wedge + term
    if Z_vec_wedge is None:
        raise ValueError(
            f"kgrid {tuple(int(n) for n in wfn.kgrid)} has no collapsed axis")
    if is_full:
        Z_vec = Z_vec_wedge
    else:
        Z_vec = unfold_vector(
            sym, Z_vec_wedge,
            wedge=("ibz_star" if w_arr is not None else "file"),
            axial=False, time_odd=False, component_axis=-3)
    position = jnp.zeros_like(Z_vec)
    for axis in axes:
        Z_full = jnp.einsum("j,kjmn->kmn", bhat[axis], Z_vec, optimize=True)
        Z_full = 0.5 * (Z_full + _sharded_dagger(Z_full, geom.mesh))
        position = position.at[:, axis].set(Z_full)
    return position, centers


def publish_dft_velocity(path, velocity_kmajor, psi_G, *, wfn, sym, geom,
                         gtab_file, mesh, nbands, effective_nspinor, bispinor,
                         hubbard_provenance, wfn_path,
                         vnl_included, rcond, emit=print,
                         velocity_kinetic=None,
                         return_collapsed_position: bool = False,
                         k_spec=None, wedge_labels=None,
                         io=None, group: str = "",
                         wfn_fingerprint_str: str | None = None,
                         write_berry_connection: bool = False,
                         velocity_dft_from_dipole: bool = False,
                         pt_star=None):
    """The artifact's velocity stage, from the producer's live sweep."""
    import common.timing as timing
    from common.parallel_transport import wfn_fingerprint_collective

    position = centers = rot_pos = None
    if collapsed_axes(wfn.kgrid):
        if pt_star is not None:
            position, centers, rot_pos = collapsed_axis_position_operators_ibz(
                psi_G, wfn=wfn, sym=sym, geom=geom, gtab_file=gtab_file,
                emit=emit, k_spec=k_spec, wedge_labels=wedge_labels)
        else:
            position, centers = collapsed_axis_position_operators(
                psi_G, wfn=wfn, sym=sym, geom=geom, gtab_file=gtab_file,
                emit=emit, k_spec=k_spec, wedge_labels=wedge_labels)
    eff_fp = (
        str(wfn_fingerprint_str)
        if wfn_fingerprint_str is not None
        else wfn_fingerprint_collective(wfn, mesh=mesh)
    )
    with timing.section("parallel_transport_velocity"):
        position_dir_major = initialize_parallel_transport_artifact(
            path, wfn=wfn, sym=sym, mesh=mesh, nbands=nbands,
            effective_nspinor=effective_nspinor, bispinor=bispinor,
            velocity_dft_kmajor=velocity_kmajor,
            hubbard_provenance=hubbard_provenance, wfn_path=wfn_path,
            wfn_fingerprint=eff_fp,
            vnl_included=vnl_included,
            rcond=rcond, collapsed_position_kmajor=position,
            collapsed_axis_centers=centers,
            velocity_kinetic_kmajor=velocity_kinetic,
            return_position_dir_major=bool(return_collapsed_position),
            io=io, group=group,
            write_berry_connection=bool(write_berry_connection),
            velocity_dft_from_dipole=bool(velocity_dft_from_dipole),
            pt_star=pt_star,
            rot_pos_k=rot_pos)
    if return_collapsed_position:
        return position_dir_major
    return None


def complete_parallel_transport(path, *, wfn, sym, mesh, nbands,
                                bispinor: bool = False,
                                bispinor_lift: str | None = None,
                                batched_route="auto", eigh_backend="auto",
                                rcond, velocity_only, atol, rtol,
                                report, head_nbands=None,
                                preloaded_velocity_kmajor=None,
                                preloaded_velocity_ibz_kmajor=None,
                                pt_star=None,
                                preloaded_collapsed_position=None,
                                preloaded_parent_psi=None,
                                allow_full_bz_fallback: bool = False,
                                group: str = "",
                                write_berry_connection: bool = False) -> None:
    """The links, the fourth-order connection and the velocity-identity gate.

    ``velocity_only`` stops after the velocity stage: the link stream, the
    connection and the validation are skipped, which is what the
    ``sc_head_update = dft_velocity`` consumer
    (``gw.qsgw_head.load_dft_velocity_head``) reads, on decks whose mesh
    cannot support the link stencil (a collapsed or undersampled axis).
    Otherwise the reconstructed covariant velocity is measured against the
    exact one on the head's bands and stamped; the per-axis receipt goes to
    ``report``.  The error is a diagnostic here: the QSGW head judges it on
    its own Sigma correction (``gw.qsgw_head.link_correction_bound``).
    """
    import common.timing as timing
    from .onebody import invalidate_onebody_cache

    grp = str(group or "").strip("/")
    if velocity_only:
        if grp:
            with SlabIO(str(path), mode="a", mesh=mesh, group=grp) as io:
                io.stamp_dataset_attrs("/", {"complete": np.int32(1), "velocity_only": True})
            invalidate_onebody_cache(path)
        log.info("  DFT velocity-only parallel-transport artifact: no "
                 "links, no connection, no validation (--parallel-transport"
                 "-velocity-only).")
        log.info(f"\nWrote DFT-velocity-only parallel-transport data to {path}")
        return

    nb_int = int(nbands)
    nb_storage = band_storage_extent(mesh, nb_int)
    nk_full = int(sym.nk_tot)
    has_preloaded_vel = (
        (preloaded_velocity_kmajor is not None
         and tuple(preloaded_velocity_kmajor.shape) == (nk_full, 3, nb_storage, nb_storage))
        or (preloaded_velocity_ibz_kmajor is not None
            and pt_star is not None
            and tuple(preloaded_velocity_ibz_kmajor.shape)
            == (int(pt_star.nk_ibz), 3, nb_storage, nb_storage))
    )
    # Check if we can share ONE SlabIO(mode="a") across links+conn and validation
    # (only when links fit in memory AND velocity is preloaded so validation needs zero mode="r" reopen).
    kgrid = tuple(int(n) for n in np.asarray(wfn.kgrid).reshape(3))
    can_share_a_io = False
    if has_preloaded_vel and not undersampled_link_axes(kgrid):
        from common.gpu_utils import device_budget_bytes
        reduced = link_symmetry_reduction_applies(sym, kgrid, wfn=wfn, nbands=nb_int)
        source_steps_est = wfn_link_stencil(wfn).steps
        n_stored_edges = (
            int(_minimal_edge_orbit_table(sym, wfn, source_steps_est)["n_orbits"])
            if reduced else int(sym.nk_tot) * int(source_steps_est.shape[0])
        )
        links_per_rank = (
            float(n_stored_edges) * float(nb_storage) * float(nb_storage) * 16.0
            / max(1, int(mesh.size))
        )
        can_share_a_io = links_per_rank <= 0.25 * float(device_budget_bytes())

    shared_cm = (
        SlabIO(str(path), mode="a", mesh=mesh, group=grp)
        if can_share_a_io else nullcontext(None)
    )
    with shared_cm as shared_io:
        with timing.section("parallel_transport_links"):
            links_state = write_parallel_transport_artifact(
                path, wfn=wfn, sym=sym, mesh=mesh, nbands=nbands,
                bispinor=bool(bispinor), bispinor_lift=bispinor_lift,
                batched_route=batched_route,
                eigh_backend=eigh_backend, rcond=rcond,
                return_links_state=True,
                preloaded_collapsed_position=preloaded_collapsed_position,
                preloaded_parent_psi=preloaded_parent_psi,
                allow_full_bz_fallback=allow_full_bz_fallback,
                group=grp,
                write_berry_connection=bool(write_berry_connection),
                io=shared_io)
        with timing.section("parallel_transport_validation"):
            en_np, occ_np = _full_band_tables(wfn, sym, nb_int)
            if nb_storage > nb_int:
                en_np = np.pad(en_np, ((0, 0), (0, nb_storage - nb_int)))
                occ_np = np.pad(occ_np, ((0, 0), (0, nb_storage - nb_int)))
            preloaded_velocity = None
            if (preloaded_velocity_kmajor is not None
                    and tuple(preloaded_velocity_kmajor.shape)
                    == (nk_full, 3, nb_storage, nb_storage)):
                preloaded_velocity = _moveaxis_k_dir_fn(mesh)(preloaded_velocity_kmajor)
                if nb_storage > nb_int:
                    preloaded_velocity = _zero_past_judged_sharded(
                        preloaded_velocity, nb_int, mesh=mesh)
            elif (preloaded_velocity_ibz_kmajor is not None
                    and pt_star is not None
                    and tuple(preloaded_velocity_ibz_kmajor.shape)
                    == (int(pt_star.nk_ibz), 3, nb_storage, nb_storage)):
                from .dipole import unfold_dipole_polar_sharded
                v_ibz_dir = _moveaxis_k_dir_fn(mesh)(preloaded_velocity_ibz_kmajor)
                preloaded_velocity = unfold_dipole_polar_sharded(
                    v_ibz_dir,
                    irr_idx=pt_star.irr_idx_k,
                    is_anti=pt_star.is_anti_k,
                    rot_cart=pt_star.rot_cart_k,
                    mesh=mesh,
                )
                if v_ibz_dir is not preloaded_velocity and isinstance(v_ibz_dir, jax.Array) and not v_ibz_dir.is_deleted():
                    v_ibz_dir.delete()
                del v_ibz_dir
                if nb_storage > nb_int:
                    preloaded_velocity = _zero_past_judged_sharded(
                        preloaded_velocity, nb_int, mesh=mesh)
            metrics = validate_parallel_transport_artifact(
                path, mesh=mesh, kgrid=wfn.kgrid, nbands=nbands,
                bvec_cart=np.asarray(wfn.bvec) * float(wfn.blat),
                atol=atol, rtol=rtol, head_nbands=head_nbands,
                preloaded_links_state=links_state,
                preloaded_energies=en_np,
                preloaded_occupations=occ_np,
                preloaded_velocity=preloaded_velocity,
                group=grp,
                io=shared_io)
            del preloaded_velocity
    invalidate_onebody_cache(path)
    del links_state
    verdict = "within rtol" if metrics["passed"] else "above rtol (diagnostic)"
    log.info(f"  DFT covariant-velocity reconstruction: {verdict}; "
             f"max_abs={metrics['max_abs']:.6e}, "
             f"max_rel={metrics['max_rel']:.6e}")
    log.info(f"\nWrote parallel-transport data to {path}")
    report.heading("Parallel-transport validation")
    report.emit(f"Links on bands 1-{int(nbands)} along "
                f"{int(metrics['link_directions'])} +/- step pairs "
                "(common.parallel_transport.link_stencil); velocity judged "
                f"on bands 1-{int(metrics['band_stop'])} (the head)")
    report.emit(f"Covariant DFT velocity: {verdict}; relative L2 on the "
                "head's elements (transitions, Fermi-surface diagonal)="
                f"{float(metrics['head_set_relative_l2']):.4e} (the SC head's "
                "link error); "
                f"max abs={float(metrics['max_abs']):.5e}; "
                f"max rel={float(metrics['max_rel']):.5e}")
    rule = {0: "position", 2: "order-2", 4: "order-4"}
    report.emit(
        "Per axis (rule, max|dv| of max|v|, head S_aa "
        "reconstructed/exact): " + ", ".join(
            f"{a}={rule[int(o)]} {e:.3e} of {x:.3e}, {r:.4f}"
            for a, o, e, x, r in zip(
                "xyz", metrics["stencil_orders"],
                metrics["max_abs_by_axis"],
                metrics["exact_max_abs_by_axis"],
                metrics["head_response_ratio_by_axis"]))
        + "; head response rel="
        f"{float(metrics['head_response_relative_frobenius']):.3e}, "
        "transition overlap="
        f"{float(metrics['transition_overlap_real']):.6f}")
