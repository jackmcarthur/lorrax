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
    link_covariant_derivative,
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
from distrib_la import eigh_local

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

@lru_cache(maxsize=None)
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


@lru_cache(maxsize=None)
def _tile_overlap_scan_fn(mesh):
    """Fused tile overlap scan using O(1/P) G-slab all_to_all + local GEMM + reduce_scatter.

    Streams centres (outer scan) and directions (inner scan) directly from band-sharded
    spheres ``P(None, ('x','y'), None, None)``, matching ``common.mtxel_sweep``'s O(1/P)
    pattern and eliminating the O(1/sqrt(P)) band-gather traffic per tile. Returns
    ``(m_c * nd, nb_pad, nb_pad)`` at ``P(None, 'x', 'y')`` ready for batched polar.
    """
    from common.collectives import warm_mesh_cliques
    from common.contract_bands import (bands_to_contraction_slabs,
                                       reduce_scatter_to_band_block)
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

        def _contract_edge(bra_g, ket_g):
            if n_ranks == 1:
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
                return None, _contract_edge(bra_g, ket_g)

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


def wfn_link_stencil(wfn):
    """:func:`common.parallel_transport.link_stencil` on this WFN's mesh."""
    return link_stencil(
        tuple(int(n) for n in np.asarray(wfn.kgrid).reshape(3)),
        np.asarray(wfn.bvec, dtype=np.float64) * float(wfn.blat))


def link_symmetry_reduction_applies(sym, kgrid, *, wfn=None) -> bool:
    """Whether the IBZ link stream + directed-edge unfold is DEFINED here.

    The reduction stores one link per (IBZ k, elementary +b_i/N_i step) and
    recovers every full-BZ link by mapping those edges through the point
    group.  That is only possible when the symmetry image of an elementary
    mesh step is again an elementary mesh step up to sign — i.e. when the
    point group acts on the PRIMITIVE reciprocal basis as signed
    permutations.  True for simple-cubic/tetragonal/orthorhombic primitive
    cells; FALSE for bcc and fcc primitive cells, where the cubic group
    sends [1,0,0] to [0,1,1] (measured on the sodium 8x8x8 bcc deck,
    2026-08-15).  ``directed_edge_orbit_table`` refuses in that case and
    names this escape hatch; when it does not apply the links are streamed
    on the FULL BZ and the unfold degenerates to the identity.

    Uses the same step map as
    ``symmetry_maps.directed_edges._mapped_step``: round(S @ (b/N) * N).

    With ``wfn`` the directed-edge table itself must also complete: a point
    represented through time reversal (k1 = -k2) makes the edge
    ``k1 -> k1 + b`` the reverse of itself, and with ``+b`` steps only it
    has no stored image (``PT-EDGE-INCOMPLETE``; MoS2 3x3x1).  Then the
    links are streamed on the full BZ, as on bcc/fcc.
    """
    if wfn is not None and not undersampled_link_axes(kgrid) \
            and not np.array_equal(
                wfn_link_stencil(wfn).steps, np.eye(3, dtype=np.int32)):
        # The IBZ edge stream stores the three elementary steps; a shell
        # with other steps (bcc, fcc, hexagonal) streams the full BZ.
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
    if wfn is None:
        return True
    from symmetry_maps import directed_edge_orbit_table
    try:
        directed_edge_orbit_table(
            kgrid=np.asarray(wfn.kgrid, dtype=np.int32),
            kgrid_shift=np.asarray(wfn.shift, dtype=np.float64),
            sym_mats_k=np.asarray(sym.sym_mats_k, dtype=np.int32),
            irr_idx_k=np.asarray(sym.irr_idx_k, dtype=np.int32),
            sym_idx_k=np.asarray(sym.sym_idx_k, dtype=np.int32),
            source_full_ids=np.asarray(sym.kirr_fullids, dtype=np.int32),
            source_steps=np.eye(3, dtype=np.int32),
            n_sym_spatial=int(wfn.ntran),
            target_steps=np.eye(3, dtype=np.int32))
    except ValueError as exc:
        if "PT-EDGE-INCOMPLETE" not in str(exc):
            raise
        return False
    return True


__all__ = [
    "collapsed_axis_position_operators",
    "complete_parallel_transport",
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
    "line_index_table",
    "link_symmetry_reduction_applies",
    "stored_link_steps",
    "wfn_link_stencil",
    "initialize_parallel_transport_artifact",
    "load_full_bz_links",
    "load_link_singular_values",
    "transported_frame",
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
):
    """Create the schema and write exact velocity before the WFN stream.

    ``vnl_included`` is the operator provenance of the stored velocity
    ``v = p + i[V_NL, r]``: whether V_NL is in it at all.  It is REQUIRED and
    written as the scalar dataset ``vnl_included`` (i32), the same fact
    ``dipole.h5`` stamps as ``prov_skip_vnl``.

    ``collapsed_position_kmajor`` ``(nk_full, 3, nb_pad, nb_pad)`` is the
    position operator ``Z_a`` of every collapsed axis (zero elsewhere), the
    connection those axes use instead of a link stencil
    (``common.parallel_transport.link_stencil_orders``); it is REQUIRED when
    the k grid has a collapsed axis and refused when it has none.
    ``collapsed_axis_centers`` are the three slab/wire centre fractional
    coordinates (NaN on stencil axes), stamped for provenance.

    This is a separate transaction so the dipole producer can release its
    resident full-BZ wavefunctions and sharded velocity before loading the
    central/neighbor spheres. The only simultaneous large device objects in
    the link stage are therefore one fixed tile of central spheres and their
    forward neighbours (:func:`_link_center_tile`) and one distributed band
    tile.

    UNCONDITIONAL ON ``kgrid``.  ``v^DFT = p + i[r,V_NL]`` (Stage A of
    ``reports/metal_head_pt_pipelines_2026-08-23/PLAN.md``) is gauge-free and
    needs no neighbouring k-point at all, so it carries no mesh-density
    requirement.  The advertised fourth-order +/-2 link stencil DOES need one
    -- :func:`undersampled_link_axes` -- but that need belongs to the link
    and connection stages :func:`write_parallel_transport_artifact` appends
    afterward, not to this transaction.  Until that later call runs (or is
    never made, for a velocity-only consumer such as
    ``sc_head_update=dft_velocity``), the schema's link/connection datasets
    stay at their created-but-``connection_complete=0`` state, which is
    exactly the state :func:`gw.qsgw_head.load_parallel_transport_head`
    already refuses by name -- a links-requiring consumer handed this
    artifact before (or without) that call refuses on
    ``connection_complete is not 1``, never on a silently short read.
    Before 2026-08-23 this same 2D/undersampled case (measured on a real
    CrI3 9x9x1 deck) refused HERE instead, before velocity -- the object
    that carries no stencil requirement at all -- was ever written.
    """
    nb = int(nbands)
    kgrid = tuple(int(n) for n in np.asarray(wfn.kgrid).reshape(3))
    reduced = link_symmetry_reduction_applies(sym, kgrid, wfn=wfn)
    nk = int(sym.nk_tot)
    nrk = int(np.asarray(sym.kirr_fullids).size) if reduced else nk
    stencil = (None if undersampled_link_axes(kgrid)
               else wfn_link_stencil(wfn))
    nd = 3 if stencil is None else stencil.ndir
    energies, occupations = _full_band_tables(wfn, sym, nb)
    velocity = jnp.asarray(velocity_dft_kmajor)
    if velocity.ndim != 4 or velocity.shape[:2] != (nk, 3):
        raise ValueError(
            "velocity_dft_kmajor must be (nk_full, 3, nb_pad, nb_pad); "
            f"got {tuple(velocity.shape)}")
    if velocity.shape[-2] != velocity.shape[-1] or velocity.shape[-1] < nb:
        raise ValueError(
            f"velocity band shape {tuple(velocity.shape[-2:])} does not "
            f"contain logical nbands={nb}")
    # The velocity write stays unconditional on kgrid (docstring): a
    # two-point axis has no link rule, so it gets no order stamp here and
    # the link stage refuses it by name if it is ever asked for.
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
    if collapsed:
        position = jnp.asarray(collapsed_position_kmajor)
        if tuple(position.shape) != tuple(velocity.shape):
            raise ValueError(
                "collapsed_position_kmajor must match the velocity shape "
                f"{tuple(velocity.shape)}; got {tuple(position.shape)}")
    centers = np.full(3, np.nan, dtype=np.float64)
    if collapsed_axis_centers is not None:
        centers = np.asarray(collapsed_axis_centers, dtype=np.float64)
        if centers.shape != (3,):
            raise ValueError(
                f"collapsed_axis_centers must be three values; got "
                f"{centers.shape}")

    with SlabIO(str(path), mode="w", mesh=mesh) as io:
        io.create_dataset(
            LINKS_DATASET, shape=(nrk, nd, nb, nb), dtype=np.complex128,
            attrs={
                "k_storage": ("ibz_source_edges" if reduced
                              else "full_bz_source_edges"),
                "orientation": "L_d(k) X(k+b_d) L_d(k)^H",
                "source_steps": ("link_stencil steps: one of each +/- pair "
                                 "of a Marzari-Vanderbilt shell set"),
                "band_layout": "P(None,None,x,y)",
                "gauge": "WfnLoader generated full-BZ gauge",
            })
        io.create_dataset(
            SINGULAR_VALUES_DATASET, shape=(nrk, nd, nb), dtype=np.float64,
            attrs={
                "k_storage": ("ibz_source_edges" if reduced
                              else "full_bz_source_edges"),
                "source_steps": "link_stencil steps",
                "ordering": "descending",
                "distribution": "replicated O(nband) diagnostic",
            })
        io.create_dataset(
            VELOCITY_DFT_DATASET, shape=(3, nk, nb, nb),
            dtype=np.complex128,
            attrs={
                "k_storage": "full_bz",
                "components": "Cartesian",
                "band_layout": "P(None,None,x,y)",
                "units": "WFN velocity convention",
                "manifold": "bands [band_start, band_stop)",
            })
        if velocity_kinetic_kmajor is not None:
            io.create_dataset(
                VELOCITY_KINETIC_DATASET, shape=(3, nk, nb, nb),
                dtype=np.complex128,
                attrs={
                    "k_storage": "full_bz",
                    "components": "Cartesian",
                    "band_layout": "P(None,None,x,y)",
                    "units": "WFN velocity convention",
                    "operator": "p alone (no V_NL, no V_U)",
                })
        if position is not None:
            # Only a grid with a collapsed axis carries the dataset; a 3D
            # artifact's schema is unchanged.
            io.create_dataset(
                COLLAPSED_POSITION_DATASET, shape=(3, nk, nb, nb),
                dtype=np.complex128,
                attrs={
                    "k_storage": "full_bz",
                    "components": ("reduced reciprocal coordinates: "
                                   "Z_a = <m| b_a . r |n> = 2 pi <m| f_a |n>"),
                    "band_layout": "P(None,None,x,y)",
                    "hermitian": True,
                    "nonzero_axes": "collapsed (one-point) axes only",
                    "branch_cut": ("centre of the largest vacuum gap "
                                   "(collapsed_axis_vacuum_gap)"),
                })
        io.create_dataset(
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
        io.create_dataset(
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
        velocity_dir_major = move_k_dir(velocity)
        io.write_slab(VELOCITY_DFT_DATASET, velocity_dir_major)
        if velocity_kinetic_kmajor is not None:
            io.write_slab(VELOCITY_KINETIC_DATASET, move_k_dir(velocity_kinetic_kmajor))
        position_dir_major = None
        if position is not None:
            position_dir_major = move_k_dir(position)
            io.write_slab(COLLAPSED_POSITION_DATASET, position_dir_major)
        if orders is not None:
            io.write_attr("link_stencil_orders",
                          np.asarray(orders, dtype=np.int32))
        if stencil is not None:
            io.write_attr("link_stencil_step_orders",
                          np.asarray(stencil.orders, dtype=np.int32))
            io.write_attr("link_stencil_coefficients", stencil.coefficients)
        io.write_attr("collapsed_axis_flags",
                      np.asarray([int(n == 1) for n in kgrid],
                                 dtype=np.int32))
        io.write_attr("collapsed_axis_center_frac", centers)
        io.write_attr(ENERGIES_DATASET, energies)
        io.write_attr(OCCUPATIONS_DATASET, occupations)
        io.write_attr("schema_version", np.int32(SCHEMA_VERSION))
        io.write_attr("band_start", np.int32(0))
        io.write_attr("band_stop", np.int32(nb))
        io.write_attr("spin_channel", np.int32(0))
        io.write_attr("effective_nspinor", np.int32(effective_nspinor))
        io.write_attr("bispinor", np.int32(bool(bispinor)))
        io.write_attr("vnl_included", np.int32(bool(vnl_included)))
        io.write_attr("kgrid", np.asarray(wfn.kgrid, dtype=np.int32))
        io.write_attr("kgrid_shift", np.asarray(wfn.shift, dtype=np.float64))
        io.write_attr("reduced_spacing",
                      1.0 / np.asarray(wfn.kgrid, dtype=np.float64))
        io.write_attr(
            "reciprocal_lattice_cart",
            np.asarray(wfn.bvec, dtype=np.float64) * float(wfn.blat))
        io.write_attr("irr_idx_k", np.asarray(sym.irr_idx_k, dtype=np.int32))
        io.write_attr("sym_idx_k", np.asarray(sym.sym_idx_k, dtype=np.int32))
        io.write_attr(
            "wfn_path_utf8",
            np.frombuffer(str(wfn_path).encode("utf-8"), dtype=np.uint8))
        io.write_attr(
            "wfn_fingerprint_utf8",
            np.frombuffer(
                str(wfn_fingerprint).encode("utf-8"), dtype=np.uint8).astype(np.int32))
        io.write_attr("polar_rcond", np.float64(rcond))
        if hubbard_provenance is not None:
            # DFT+U stamp (psp.hubbard_ops): 'none' or the JSON of occupations
            # hash, U/J/B, formulation, projector.  Absent = pre-V_U file.
            io.write_attr(
                HUBBARD_PROVENANCE_ATTR,
                np.frombuffer(str(hubbard_provenance).encode("utf-8"),
                              dtype=np.uint8).astype(np.int32))
        # Numeric convention stamps are SlabIO-readable on every backend.
        # 1 means the sole supported convention documented by this schema.
        io.write_attr("energy_units_ry", np.int32(1))
        io.write_attr("velocity_units_ry_bohr", np.int32(1))
        io.write_attr("velocity_frame_cartesian", np.int32(1))
        io.write_attr("reciprocal_units_bohr_inverse", np.int32(1))
        io.write_attr("links_symmetry_reduced", np.int32(bool(reduced)))
        io.write_attr("connection_complete", np.int32(0))
        io.write_attr("velocity_validation_complete", np.int32(0))
        io.write_attr("velocity_validation_passed", np.int32(0))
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
    bispinor: bool,
    polar_plan,
    io=None,
    return_source_links: bool = False,
    defer_attrs: bool = False,
):
    """Stream IBZ wavefunctions and write links plus fixed-reference data."""
    from wfn_loader import IBZRows

    nb = int(nbands)
    # bcc/fcc primitive cells are NOT closed under their own point group in
    # the elementary-step basis, so the IBZ edge stream cannot be unfolded
    # (see ``link_symmetry_reduction_applies``).  There the source set is the
    # full BZ and every center is addressed by its full-BZ id, exactly the
    # way the neighbor already is.
    reduced = link_symmetry_reduction_applies(
        sym, tuple(int(n) for n in np.asarray(wfn.kgrid).reshape(3)), wfn=wfn)
    source_full = (np.asarray(sym.kirr_fullids, dtype=np.int32) if reduced
                   else np.arange(int(sym.nk_tot), dtype=np.int32))
    nrk = int(source_full.size)
    source_steps = wfn_link_stencil(wfn).steps
    nd = int(source_steps.shape[0])
    full_plus = build_neighbor_table(
        sym.kvecs_asints, wfn.kgrid, source_steps)
    source_plus = full_plus[source_full]
    wraps = np.empty((nrk, nd, 3), dtype=np.int32)
    center_on_x, overlap_kernel = make_cross_k_overlap(mesh)
    # Independent small overlap faces pass through the native bounded polar
    # service; the physical Marzari-Vanderbilt direction set stays unchanged.
    from distrib_la import ROUTE_BATCH_RESHARD
    from runtime.tiles import TILE_BYTES
    from common.collectives import device_put_process_local
    route = polar_plan.batched_route
    nb_pad = int(polar_plan.n)
    # Small-band fixtures (nb_pad <= 32, dilation 2*nb_pad <= 64, e.g. h2m
    # nb_pad=12, na nb_pad=16) can carry near-singular edges (s_min ~ 4e-9..3e-7)
    # where even a 1-ULP difference between two compiled cuBLAS GEMM autotunes
    # (_tile_overlap_scan_fn vs overlap_kernel) or between cusolverDnZheevd
    # (k_local == 1) and cusolverDnZheevjBatched (k_local > 1, n_dilation <= 32)
    # amplifies to 1e-10..1e-8.  For nb_pad <= 32, keep the shared overlap_kernel
    # executable and k_local == 1 (group_size = mesh.size) across per_k/fixed/tiled
    # paths (still async with no block_until_ready when hold=True, vectorized
    # G-wrap lookup, and whole-chunk writes); production decks (nb_pad > 32,
    # e.g. Si nb=120) take the full fused nested-scan + group_size <= 64 path.
    small_dilation = (2 * nb_pad <= 64)
    if route == ROUTE_BATCH_RESHARD:
        bytes_per_slot = 352 * nb_pad * nb_pad
        k_max = max(1, int((TILE_BYTES * 3 // 4) // max(bytes_per_slot, 1)))
        if small_dilation:
            group_size = int(mesh.size)
        else:
            group_size = min(64, k_max * int(mesh.size))
    else:
        group_size = 1
    log.debug(f"  parallel-transport links: {nd*nrk} edges, group={group_size}, "
              f"polar route={route}, matrix={polar_plan.n}, "
              "raw overlaps and links at P(None,x,y)")
    overlaps = []
    # Bind the stack's layout in the executable: on a 1 x 1 mesh an eager
    # stack of P('x','y') faces carries no named layout.
    stack_faces = _stack_faces_fn(mesh)
    scan_overlaps = _tile_overlap_scan_fn(mesh)
    rep_sharding = NamedSharding(mesh, P())

    # Solved link chunks wait here in (centre, direction) order until whole
    # centres are complete; each tile is concatenated from 1-4 whole chunks
    # and written as one hyperslab (never per-edge slices or 256-arg stacks).
    solved_chunks = []
    solved_edges = [0]
    sv_chunks = []
    written = [0]
    retained_slabs = [] if return_source_links else None
    concat_centres = _concat_centres_fn(mesh, nd)
    g_index_cache: dict[int, tuple] = {}

    def _neighbor_g_index(neighbor_full: int):
        hit = g_index_cache.get(neighbor_full)
        if hit is None:
            g_n = wfn.gvecs(k=[neighbor_full])[0]
            ngn = int(wfn.ngk_valid(k=[neighbor_full])[0])
            hit = build_g_table_index(g_n, ngn)
            g_index_cache[neighbor_full] = hit
        return hit

    from common.gpu_utils import device_budget_bytes
    link_budget = float(device_budget_bytes())
    io_cm = nullcontext(io) if io is not None else SlabIO(path, mode="a", mesh=mesh)
    with io_cm as active_io:
        def flush():
            if not overlaps:
                return
            link, values = polar_plan.batched(stack_faces(*overlaps))
            solved_chunks.append(link)
            solved_edges[0] += int(link.shape[0])
            sv_chunks.append(values[:, :nb])
            overlaps.clear()

        def write_complete(*, sync_after: bool = True):
            """Write the complete centres solved so far as one hyperslab, then
            finish the write before WfnLoader enters its next collective read."""
            n_c = solved_edges[0] // nd if nd else 0
            if n_c == 0:
                return
            total_e = n_c * nd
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
            active_io.write_slab(LINKS_DATASET, centres_slab,
                                 offset=(written[0], 0, 0, 0),
                                 global_shape=(nrk, nd, nb, nb))
            if retained_slabs is not None:
                retained_slabs.append(centres_slab)
            written[0] += n_c
            del chunks, centres_slab
            if sync_after:
                active_io.sync_writes()

        # A tile of centres and the union of their forward neighbours are two
        # collective reads (the loader's union read, one window per raw
        # parent), not 1 + nd reads per centre.  When one centre's spheres do
        # not fit the tile (``hold`` False), each neighbour is read on its
        # own as it is used.  With no forward step (a 1x1x1 grid) there is no
        # edge, so nothing is read.
        tile, hold = _link_center_tile(
            mesh, nbands=nb, nspinor=4 if bispinor else int(wfn.nspinor),
            file_nspinor=int(wfn.nspinor), ngkmax=int(wfn.ngkmax), n_dir=nd,
            n_centers=nrk, budget_bytes=link_budget)
        row = _sphere_row_kernel(mesh)
        ngkmax = int(wfn.ngkmax)
        for t0 in range(0, nrk if nd else 0, tile):
            t1 = min(nrk, t0 + tile)
            n_c_tile = t1 - t0
            center_tile = wfn.load(
                bands=(0, nb),
                k=(IBZRows(tuple(range(t0, t1))) if reduced
                   else [int(k) for k in source_full[t0:t1]]),
                sharding=band_sphere_spec(), bispinor=bool(bispinor))
            neighbor_rows = np.unique(source_plus[t0:t1])
            neighbor_tile = (wfn.load(
                bands=(0, nb), k=[int(k) for k in neighbor_rows],
                sharding=band_sphere_spec(), bispinor=bool(bispinor))
                if hold else None)
            neighbor_at = {int(k): j for j, k in enumerate(neighbor_rows)}

            if hold and not small_dilation:
                # Build all G-wrap lookup tables for this tile on host using
                # cached sorted neighbour keys, then transfer once per tile and
                # run a single fused nested-scan overlap kernel per polar group.
                neigh_idx_np = np.empty((n_c_tile, nd), dtype=np.int32)
                g_idx_np = np.empty((n_c_tile, nd, ngkmax), dtype=np.int32)
                g_val_np = np.empty((n_c_tile, nd, ngkmax), dtype=bool)
                center_tile_ids = (
                    IBZRows(tuple(range(t0, t1))) if reduced
                    else [int(k) for k in source_full[t0:t1]])
                g_centers = wfn.gvecs(k=center_tile_ids)
                ngk_centers = wfn.ngk_valid(k=center_tile_ids)
                for lc, ik_irr in enumerate(range(t0, t1)):
                    center_full = int(source_full[ik_irr])
                    g_center = g_centers[lc]
                    ngk_center = int(ngk_centers[lc])
                    for idir in range(nd):
                        neighbor_full = int(source_plus[ik_irr, idir])
                        wrap = g_wrap_for_step(
                            sym.unfolded_kpts, center_full, neighbor_full,
                            source_steps[idir], wfn.kgrid)
                        wraps[ik_irr, idir] = wrap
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
                    n_edges = int(raw_chunk.shape[0])
                    for e0 in range(0, n_edges, group_size):
                        e1 = min(n_edges, e0 + group_size)
                        sub = (raw_chunk if (e0 == 0 and e1 == n_edges)
                               else raw_chunk[e0:e1])
                        link_chunk, val_chunk = polar_plan.batched(sub)
                        solved_chunks.append(link_chunk)
                        solved_edges[0] += int(link_chunk.shape[0])
                        sv_chunks.append(val_chunk[:, :nb])
                del c_idx_dev, neigh_idx_dev, g_idx_dev, g_val_dev
            else:
                for ik_irr in range(t0, t1):
                    center_full = int(source_full[ik_irr])
                    center_ids = (IBZRows((ik_irr,)) if reduced else [center_full])
                    center_x = center_on_x(center_tile if n_c_tile == 1
                                           else row(center_tile, np.int32(ik_irr - t0)))
                    g_center = wfn.gvecs(k=center_ids)[0]
                    ngk_center = int(wfn.ngk_valid(k=center_ids)[0])

                    for idir in range(nd):
                        neighbor_full = int(source_plus[ik_irr, idir])
                        neighbor_ids = [neighbor_full]
                        wrap = g_wrap_for_step(
                            sym.unfolded_kpts, center_full, neighbor_full,
                            source_steps[idir], wfn.kgrid)
                        wraps[ik_irr, idir] = wrap
                        g_index, g_valid = lookup_g_wrap_indexed(
                            _neighbor_g_index(neighbor_full),
                            g_center, wrap, ngk_center=ngk_center)

                        neighbor_xy = (
                            row(neighbor_tile, np.int32(neighbor_at[neighbor_full]))
                            if hold else wfn.load(
                                bands=(0, nb), k=neighbor_ids,
                                sharding=band_sphere_spec(), bispinor=bool(bispinor)))
                        # WfnLoader owns the exact zero band pad.  distrib_la's
                        # polar contract returns the canonical partial isometry
                        # for those null directions; slicing the physical leading
                        # block is therefore well-defined and does not perturb
                        # the link.
                        raw = overlap_kernel(center_x, neighbor_xy, g_index, g_valid)
                        # Finish the contraction before releasing its spheres
                        # on the per-k fallback (hold=False).
                        if not hold:
                            raw.block_until_ready()
                        overlaps.append(raw)
                        del neighbor_xy
                        if len(overlaps) == group_size:
                            flush()
                    del center_x
            del center_tile, neighbor_tile
            # The tile's last solve group closes with the tile, so the tile
            # is one hyperslab: polar batches are independent matrices.
            # Drain before another WfnLoader collective read, but leave the
            # final tile asynchronous so it overlaps connection assembly.
            flush()
            write_complete(sync_after=(t1 < nrk))

        flush()
        write_complete(sync_after=False)
        if written[0] != (nrk if nd else 0):
            raise AssertionError(
                f"parallel-transport links: {written[0]} of {nrk} centres written")
        singular_values_device = (
            jnp.concatenate(sv_chunks, axis=0).reshape(nrk, nd, nb) if nd
            else jnp.zeros((nrk, 0, nb), dtype=jnp.float64))
        singular_values_device = jax.lax.with_sharding_constraint(
            singular_values_device, NamedSharding(mesh, P()))
        active_io.write_slab(
            SINGULAR_VALUES_DATASET, singular_values_device,
            global_shape=(nrk, nd, nb))
        link_attrs = (
            ("source_steps", source_steps),
            ("source_full_ids", source_full),
            ("source_neighbor_full_ids", source_plus),
            ("g_wrap_ibz", wraps),
            ("full_forward_neighbors", full_plus),
        )
        if not defer_attrs:
            for attr_name, attr_val in link_attrs:
                active_io.write_attr(attr_name, attr_val)
    if return_source_links:
        block_sharding = NamedSharding(mesh, P(None, None, "x", "y"))
        if nd == 0:
            source_links = jax.lax.with_sharding_constraint(
                jnp.zeros((nrk, 0, nb_pad, nb_pad), dtype=jnp.complex128),
                block_sharding)
        elif len(retained_slabs) == 1:
            source_links = retained_slabs[0]
        else:
            source_links = jax.lax.with_sharding_constraint(
                jnp.concatenate(retained_slabs, axis=0), block_sharding)
        if nb_pad > nb and nd > 0:
            source_links = _zero_past_judged_sharded(source_links, nb, mesh=mesh)
        return full_plus, source_full, source_steps, source_links, link_attrs
    return full_plus, source_full, source_steps


def _write_connection_stage(
    path: str,
    *,
    wfn,
    sym,
    mesh,
    nbands: int,
    full_plus: np.ndarray,
    source_full: np.ndarray,
    source_steps: np.ndarray,
    directed_edge_orbit_table,
    apply_band_matrix_symmetry,
    return_links_state: bool = False,
    preloaded_source_links=None,
    preloaded_collapsed_position=None,
    io=None,
    deferred_link_attrs=None,
):
    """Unfold links (in-memory or via SlabIO) and write the Berry connection once."""
    from distrib_la import cuda_lhs_jit

    nb = int(nbands)
    nb_storage = band_storage_extent(mesh, nb)
    reduced = link_symmetry_reduction_applies(
        sym, tuple(int(n) for n in np.asarray(wfn.kgrid).reshape(3)), wfn=wfn)
    table = None
    if reduced:
        table = directed_edge_orbit_table(
            kgrid=np.asarray(wfn.kgrid, dtype=np.int32),
            kgrid_shift=np.asarray(wfn.shift, dtype=np.float64),
            sym_mats_k=np.asarray(sym.sym_mats_k, dtype=np.int32),
            irr_idx_k=np.asarray(sym.irr_idx_k, dtype=np.int32),
            sym_idx_k=np.asarray(sym.sym_idx_k, dtype=np.int32),
            source_full_ids=source_full,
            source_steps=source_steps,
            n_sym_spatial=int(wfn.ntran),
            target_steps=np.eye(3, dtype=np.int32),
        )
    elif int(source_full.size) != int(sym.nk_tot):
        raise ValueError(
            "unreduced link storage must cover the full BZ; got "
            f"{int(source_full.size)} source rows for nk_tot={int(sym.nk_tot)}")
    block_spec = P(None, None, "x", "y")
    block_sharding = NamedSharding(mesh, block_spec)
    band_matmul, _ = _pt_face_matmuls(mesh, nb_storage)
    dag_fn = partial(_sharded_dagger, mesh=mesh)

    io_cm = nullcontext(io) if io is not None else SlabIO(path, mode="a", mesh=mesh)
    with io_cm as active_io:
        nd = int(np.asarray(source_steps).shape[0])
        if preloaded_source_links is not None:
            source_links = preloaded_source_links
        else:
            # This append handle did not create ``links_ibz`` even though the
            # artifact initializer did.  Register the existing logical geometry
            # collectively before the padded read: otherwise SlabIO has to learn
            # it through a serial-h5py introspection while its writable parallel
            # HDF5 handle is live, which the one-owner guard correctly refuses.
            # ``create_dataset`` is idempotent for an identical existing dataset
            # and leaves its contents untouched.
            active_io.create_dataset(
                LINKS_DATASET,
                shape=(int(source_full.size), nd, nb, nb),
                dtype=np.complex128,
            )
            source_links = active_io.read_slab(
                LINKS_DATASET,
                shape=(int(source_full.size), nd, nb_storage, nb_storage),
                partition_spec=block_spec)
        if table is None:
            # The source rows ARE the targets, in full-BZ id order, and each
            # already carries its own elementary step: the unfold is the
            # identity and no gauge/sewing operation applies.
            full_target_major = source_links
        else:
            selected = source_links[
                table["source_row"], table["source_direction"]]
            full_target_major = apply_band_matrix_symmetry(
                selected,
                antiunitary=table["antiunitary"],
                reverse=table["reverse"],
                sewing_start=None,
                sewing_end=None,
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
                # Same collective registration as ``links_ibz`` above: this
                # append handle did not create the dataset.
                active_io.create_dataset(
                    COLLAPSED_POSITION_DATASET,
                    shape=(3, int(sym.nk_tot), nb, nb), dtype=np.complex128)
                position = active_io.read_slab(
                    COLLAPSED_POSITION_DATASET,
                    shape=(3, int(sym.nk_tot), nb_storage, nb_storage),
                    partition_spec=block_spec)

        # Bind the executable output itself: a constraint after dispatch
        # cannot repair a replicated intermediate. A collapsed-axis position
        # table, when present, retains these same all-P matrix faces.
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
        # NEVER STAMP ``connection_complete = 1`` OVER AN ALL-ZERO BLOCK.
        # The artifact is created with a zero ``berry_connection_cart`` and
        # ``connection_complete = 0``, and until 2026-08-15 a bcc/fcc deck
        # left it exactly that way — the velocity stage succeeded, the
        # artifact was written, and the connection was silently a zero
        # (nk,3,nb,nb) block (measured on the ACCEPTED 24-band canonical
        # ``runs/Na/sodium_test_canonical/parallel_transport.h5``).  The
        # full-BZ link path fixed the cause; this is the guard that the
        # SYMPTOM can never be stamped as complete again, whatever the
        # cause.  One reduction on an already-resident sharded array.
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
                "wavefunctions for this deck (a bcc/fcc primitive cell has "
                "no elementary-step symmetry reduction — see "
                "link_symmetry_reduction_applies) before re-running the "
                "connection stage.  doc: "
                "docs/architecture/symmetry_register.md")
        connection_shape = (3, int(sym.nk_tot), nb, nb)
        active_io.write_slab(
            CONNECTION_REDUCED_DATASET, connection_reduced,
            global_shape=connection_shape)
        active_io.write_slab(
            CONNECTION_CART_DATASET, connection_cart,
            global_shape=connection_shape)
        if deferred_link_attrs is not None:
            for attr_name, attr_val in deferred_link_attrs:
                active_io.write_attr(attr_name, attr_val)
        if table is not None:
            active_io.write_attr("directed_edge_source_row", table["source_row"])
            active_io.write_attr(
                "directed_edge_source_direction", table["source_direction"])
            active_io.write_attr("directed_edge_sym_idx", table["sym_idx"])
            active_io.write_attr("directed_edge_reverse", table["reverse"])
            active_io.write_attr("directed_edge_antiunitary", table["antiunitary"])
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
    bispinor: bool,
    batched_route: str,
    eigh_backend: str,
    rcond: float = 1.0e-10,
    return_links_state: bool = False,
    preloaded_collapsed_position=None,
):
    """Append streamed links and the full-BZ connection to an initialized file.

    ``batched_route`` and ``eigh_backend`` are the deck's ``linalg``
    resolution (``gw_config.resolve_distrib_la_batched_route`` and
    ``gw_config.resolve_eigh_backend``): ``batch_reshard`` with ``auto``
    (``linalg = local``) solves P link polars at a time, one per rank, and
    plans no whole-mesh eigh; ``auto`` with ``distributed``
    (``linalg = distributed``) solves each link on the mesh.

    THE STENCIL GATE LIVES HERE, per axis, not in the artifact initializer
    -- this is the ONLY stage that differentiates along k.  Since 2026-09-05
    the rule is :func:`common.parallel_transport.link_stencil_orders`: >= 5
    points take the fourth-order +/-2 stencil, 3 or 4 the second-order
    +/-1 one, and a collapsed axis (``kgrid[i] == 1``, a slab normal or a
    wire's transverse directions) takes the real-space position operator
    the initializer already stored as its connection; only a two-point axis
    has no rule and refuses here.  The link stream itself runs on every
    axis (a collapsed axis's forward neighbour is the point itself through
    the reciprocal vector ``b_i``; the derivative kernels never read that
    link).
    """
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
    plan_polar, edge_table, apply_symmetry = _require_service_apis()
    nb_padded = band_storage_extent(mesh, int(nbands))
    polar_plan = plan_polar(
        mesh, n=nb_padded, backend=str(eigh_backend), rcond=float(rcond),
        batched_route=str(batched_route))
    from common.gpu_utils import device_budget_bytes
    reduced = link_symmetry_reduction_applies(sym, kgrid, wfn=wfn)
    nrk = int(np.asarray(sym.kirr_fullids).size) if reduced else int(sym.nk_tot)
    nd = int(wfn_link_stencil(wfn).steps.shape[0])
    links_per_rank = (
        float(nrk) * float(nd) * float(nb_padded) * float(nb_padded) * 16.0
        / max(1, int(mesh.size)))
    keep_links = links_per_rank <= 0.25 * float(device_budget_bytes())
    if keep_links:
        # Share one SlabIO handle across links + connection: keeps source_links
        # resident (skipping the collective links_ibz readback) and overlaps
        # the final links_ibz flush with connection assembly.
        with SlabIO(str(path), mode="a", mesh=mesh) as io:
            full_plus, source_full, source_steps, source_links, link_attrs = (
                _write_link_stage(
                    str(path), wfn=wfn, sym=sym, mesh=mesh, nbands=int(nbands),
                    bispinor=bool(bispinor), polar_plan=polar_plan,
                    io=io, return_source_links=True, defer_attrs=True))
            return _write_connection_stage(
                str(path), wfn=wfn, sym=sym, mesh=mesh, nbands=int(nbands),
                full_plus=full_plus, source_full=source_full,
                source_steps=source_steps,
                directed_edge_orbit_table=edge_table,
                apply_band_matrix_symmetry=apply_symmetry,
                return_links_state=return_links_state,
                preloaded_source_links=source_links,
                preloaded_collapsed_position=preloaded_collapsed_position,
                io=io, deferred_link_attrs=link_attrs)
    full_plus, source_full, source_steps = _write_link_stage(
        str(path), wfn=wfn, sym=sym, mesh=mesh, nbands=int(nbands),
        bispinor=bool(bispinor), polar_plan=polar_plan)
    return _write_connection_stage(
        str(path), wfn=wfn, sym=sym, mesh=mesh, nbands=int(nbands),
        full_plus=full_plus, source_full=source_full,
        source_steps=source_steps,
        directed_edge_orbit_table=edge_table,
        apply_band_matrix_symmetry=apply_symmetry,
        return_links_state=return_links_state,
        preloaded_collapsed_position=preloaded_collapsed_position)


def _dagger(matrices):
    return jnp.swapaxes(jnp.conj(matrices), -1, -2)


def line_index_table(
    forward_neighbors: np.ndarray,
    direction: int,
    extent: int,
) -> np.ndarray:
    """Return ``(n_lines, extent)`` full-BZ ids of every ``+b_i`` cycle.

    The mesh is a torus, so repeatedly following one elementary step
    partitions the full BZ into ``nk/extent`` disjoint cycles of exactly
    ``extent`` points.  This is a host-side O(nk) integer walk over the
    stored neighbour table, so it makes no assumption about how the full-BZ
    rows happen to be flattened.  It REFUSES on anything that is not that
    partition, because a short or overlapping cycle would silently make the
    transported frame multi-valued.
    """
    plus = np.asarray(forward_neighbors, dtype=np.int64)
    idir = int(direction)
    n = int(extent)
    if plus.ndim != 2 or plus.shape[1] != 3:
        raise ValueError(
            f"forward_neighbors must be (nk, 3); got {plus.shape}")
    if not 0 <= idir < 3:
        raise ValueError(f"direction must be 0, 1 or 2; got {direction}")
    nk = int(plus.shape[0])
    if n <= 0 or nk % n:
        raise ValueError(
            f"direction {idir} extent {n} does not divide nk={nk}")
    seen = np.zeros(nk, dtype=bool)
    lines = []
    for start in range(nk):
        if seen[start]:
            continue
        line = [start]
        seen[start] = True
        node = start
        for _ in range(n - 1):
            node = int(plus[node, idir])
            if seen[node]:
                raise ValueError(
                    f"direction {idir} cycle through k={start} closes after "
                    f"{len(line)} of {n} steps; the neighbour table is not a "
                    "uniform torus")
            line.append(node)
            seen[node] = True
        if int(plus[node, idir]) != start:
            raise ValueError(
                f"direction {idir} cycle through k={start} does not close "
                f"after {n} steps")
        lines.append(line)
    return np.asarray(lines, dtype=np.int64)


def _sharded_identity_stack(n_lines: int, nb: int, dtype, mesh):
    """Allocate ``(n_lines, nb, nb)`` identity directly at ``P(None, 'x', 'y')``."""
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    line_sharding = NamedSharding(mesh, P(None, "x", "y"))
    if nb % px != 0 or nb % py != 0:
        return jax.jit(
            lambda: jnp.broadcast_to(jnp.eye(nb, dtype=dtype), (n_lines, nb, nb)),
            out_shardings=line_sharding,
        )()
    nbx, nby = nb // px, nb // py

    def _make():
        m_idx = jax.lax.axis_index("x") * nbx + jnp.arange(nbx, dtype=jnp.int32)
        n_idx = jax.lax.axis_index("y") * nby + jnp.arange(nby, dtype=jnp.int32)
        eye_tile = (m_idx[:, None] == n_idx[None, :]).astype(dtype)
        return jnp.broadcast_to(eye_tile[None, :, :], (n_lines, nbx, nby))

    return jax.jit(jax.shard_map(
        _make, mesh=mesh, in_specs=(),
        out_specs=P(None, "x", "y"), check_vma=False))()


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


def transported_frame(
    links_direction,
    forward_neighbors: np.ndarray,
    direction: int,
    extent: int,
    *,
    mesh,
    band_matmul,
) -> tuple[jax.Array, float]:
    """Return the frame parallel-transported along one reduced direction.

    All ``(n_lines, nb, nb)`` and ``(nk, nb, nb)`` intermediates — including
    the holonomy ``S``, its Hermitian eigensolve via ``distrib_la``, the
    per-step twist factors, and the output frame ``U`` — stay 2D-sharded at
    ``P(None, 'x', 'y')`` from allocation to return (zero ``O(nk * nb^2)``
    replication on any rank).
    """
    import distrib_la
    from lxkit import ordered_psum

    links = jnp.asarray(links_direction)
    order = line_index_table(forward_neighbors, direction, extent)
    n_lines, n = order.shape
    nk, nb = int(links.shape[0]), int(links.shape[-1])
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    line_sharding = NamedSharding(mesh, P(None, "x", "y"))
    can_shard_2d = (nb % px == 0 and nb % py == 0)

    eye_stack = _sharded_identity_stack(n_lines, nb, links.dtype, mesh)
    frames = [eye_stack]
    for step in range(1, n):
        step_links = links[order[:, step - 1]]
        frames.append(band_matmul(_sharded_dagger(step_links, mesh), frames[-1]))
    last_links = links[order[:, n - 1]]
    holonomy = band_matmul(_sharded_dagger(last_links, mesh), frames[-1])
    holonomy = jax.lax.with_sharding_constraint(holonomy, line_sharding)

    if can_shard_2d:
        nbx, nby = nb // px, nb // py
        S_dag = _sharded_dagger(holonomy, mesh)

        def _combo_and_defect(s_loc, sd_loc):
            herm = 0.5 * (s_loc + sd_loc)
            aherm = (s_loc - sd_loc) / 2.0j
            h_combo = herm + 0.7548 * aherm
            m_idx = jax.lax.axis_index("x") * nbx + jnp.arange(nbx, dtype=jnp.int32)
            n_idx = jax.lax.axis_index("y") * nby + jnp.arange(nby, dtype=jnp.int32)
            eye_tile = (m_idx[:, None] == n_idx[None, :]).astype(s_loc.dtype)
            loc_max = jnp.max(jnp.abs(s_loc - eye_tile[None, :, :]))
            return h_combo, jax.lax.pmax(loc_max, ("x", "y"))

        H_combo, defect_dev = jax.jit(jax.shard_map(
            _combo_and_defect, mesh=mesh,
            in_specs=(P(None, "x", "y"), P(None, "x", "y")),
            out_specs=(P(None, "x", "y"), P()),
            check_vma=False))(holonomy, S_dag)

        if mesh.size == 1:
            _values, V = eigh_local(H_combo)
        else:
            eigh_plan = distrib_la.plan("eigh", mesh, backend="auto")
            _values, V = eigh_plan.batched(H_combo)
        V = jax.lax.with_sharding_constraint(V, line_sharding)

        # theta = angle(diag(V† S V)) via 2D sharded SV = S @ V and O(nb) reduction.
        SV = band_matmul(holonomy, V)

        def _theta_sharded(v_loc, sv_loc):
            loc_diag = jnp.sum(jnp.conj(v_loc) * sv_loc, axis=1)  # (n_lines, nby)
            sum_x = ordered_psum(loc_diag, "x") if px > 1 else loc_diag
            full_diag = (jax.lax.all_gather(sum_x, "y", axis=1, tiled=True)
                         if py > 1 else sum_x)
            return jnp.angle(full_diag)

        theta = jax.jit(jax.shard_map(
            _theta_sharded, mesh=mesh,
            in_specs=(P(None, "x", "y"), P(None, "x", "y")),
            out_specs=P(), check_vma=False))(V, SV)

        V_dag = _sharded_dagger(V, mesh)

        def _scale_cols(v_loc, phase_rep):
            y0 = jax.lax.axis_index("y") * nby
            p_loc = jax.lax.dynamic_slice_in_dim(phase_rep, y0, nby, axis=1)
            return v_loc * p_loc[:, None, :]

        scale_cols_fn = jax.jit(jax.shard_map(
            _scale_cols, mesh=mesh,
            in_specs=(P(None, "x", "y"), P()),
            out_specs=P(None, "x", "y"), check_vma=False))

        # Stream twist step-by-step at P(None, 'x', 'y') — never materializes
        # a replicated (n, n_lines, nb, nb) twist or U array.
        twisted_steps = [frames[0]]
        for t in range(1, n):
            phase_t = jnp.exp((-1.0j * float(t) / float(n)) * theta)
            V_scaled = scale_cols_fn(V, phase_t)
            twist_t = band_matmul(V_scaled, V_dag)
            twisted_steps.append(band_matmul(frames[t], twist_t))

        from common.collectives import replicate_to_mesh
        inv_order = replicate_to_mesh(
            np.argsort(order.T.reshape(-1)).astype(np.int32), mesh)

        def _assemble_U(inv_idx, *step_tiles):
            stacked_loc = jnp.stack(step_tiles, axis=0)  # (n, n_lines, nbx, nby)
            flat_loc = stacked_loc.reshape(nk, nbx, nby)
            return jnp.take(flat_loc, inv_idx, axis=0)

        U = jax.jit(jax.shard_map(
            _assemble_U, mesh=mesh,
            in_specs=(P(),) + (P(None, "x", "y"),) * n,
            out_specs=P(None, "x", "y"), check_vma=False))(inv_order, *twisted_steps)
        defect = float(jax.device_get(defect_dev))
        return U, defect

    # Fallback only when nb is not divisible by mesh axes (tiny non-padded unit tests).
    S = jax.lax.with_sharding_constraint(holonomy, NamedSharding(mesh, P()))
    eye = jnp.eye(nb, dtype=S.dtype)
    hermitian = 0.5 * (S + _dagger(S))
    antihermitian = (S - _dagger(S)) / 2.0j
    _values, V = eigh_local(hermitian + 0.7548 * antihermitian)
    theta = jnp.angle(jnp.diagonal(
        _dagger(V) @ S @ V, axis1=-2, axis2=-1))
    exponents = -jnp.arange(n, dtype=jnp.float64) / float(n)
    phase = jnp.exp(1.0j * exponents[:, None, None] * theta[None])
    twist = jnp.einsum("lij,tlj,lkj->tlik", V, phase, jnp.conj(V),
                       optimize=True)
    stack_sharding = NamedSharding(mesh, P(None, None, "x", "y"))
    twist = jax.lax.with_sharding_constraint(twist, stack_sharding)
    stacked = jax.lax.with_sharding_constraint(
        jnp.stack(frames, axis=0), stack_sharding)
    twisted = make_distributed_band_matmul(mesh, n_batch_axes=2)(
        stacked, twist)
    inv_order = jnp.asarray(np.argsort(order.T.reshape(-1)), dtype=jnp.int32)
    U = jax.lax.with_sharding_constraint(
        jnp.take(twisted.reshape(nk, nb, nb), inv_order, axis=0), line_sharding)
    defect = float(jax.device_get(jnp.max(jnp.abs(S - eye[None]))))
    return U, defect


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
    write_velocity_validation(path, mesh=mesh, metrics=metrics)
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


def load_full_bz_links(
    io,
    *,
    mesh,
    nk: int,
    nb_storage: int,
    nb_logical: int,
    nd: int | None = None,
):
    """Read the stored links and return them as ``(nd, nk, nb, nb)``.

    ``nd`` is the stored ``source_steps`` count (the artifact's
    :func:`common.parallel_transport.link_stencil`).

    The link stage stores either one row per full-BZ point (bcc/fcc, where
    ``link_symmetry_reduction_applies`` is false) or one row per IBZ point
    plus the directed-edge orbit table that unfolds it.  Both layouts are
    stamped on the artifact, so the gate reads whichever is there rather
    than rebuilding the table from a SymMaps it does not own.
    """
    block_spec = P(None, None, "x", "y")
    source_full = np.asarray(io.read_slab(
        "source_full_ids", partition_spec=P(None), as_numpy=True))
    n_source = int(source_full.size)
    n_dir = int(stored_link_steps(io).shape[0]) if nd is None else int(nd)
    stored = io.read_slab(
        LINKS_DATASET, shape=(n_source, n_dir, nb_storage, nb_storage),
        partition_spec=block_spec)
    if n_source == nk:
        links = jnp.moveaxis(stored, 1, 0)
    else:
        try:
            from symmetry_maps import apply_band_matrix_symmetry
        except (ImportError, AttributeError) as exc:
            raise RuntimeError(
                "unfolding symmetry-reduced parallel-transport links requires "
                "symmetry_maps.apply_band_matrix_symmetry; merge the symmetry "
                "service lane") from exc

        def _table(name):
            return np.asarray(io.read_slab(
                f"directed_edge_{name}", shape=(nk, 3),
                partition_spec=P(None, None), as_numpy=True))

        selected = stored[_table("source_row"), _table("source_direction")]
        unfolded = apply_band_matrix_symmetry(
            selected,
            antiunitary=_table("antiunitary"),
            reverse=_table("reverse"),
            sewing_start=None,
            sewing_end=None,
        )
        links = jnp.moveaxis(unfolded, 1, 0)

    nb = int(nb_logical)
    if not 0 < nb <= int(nb_storage):
        raise ValueError(
            f"logical link manifold {nb} outside storage {nb_storage}")
    if int(nb_storage) > nb:
        # The stored pad block is zero.  Identity links make a pad operator
        # exactly inert under finite-link transport without changing any
        # logical row or column.
        links = _add_pad_identity_links(links, nb, mesh)
    return links


def load_link_singular_values(io, *, nb_logical: int) -> np.ndarray:
    """Read the per-source-k, per-direction link overlap singular values.

    Returns ``(n_source, nd, nb_logical)``, descending along the last axis
    (the dataset's own ``ordering`` attribute; see
    :data:`SINGULAR_VALUES_DATASET`'s ``create_dataset`` call).  ``n_source``
    is the IBZ row count on a symmetry-reduced deck or ``nk_tot`` on an
    unreduced (bcc/fcc) one -- WHICHEVER the artifact actually stored, read
    from ``source_full_ids`` exactly as :func:`load_full_bz_links` does, so
    the two never disagree about how many rows exist.

    UNLIKE the links themselves, singular values are NOT unfolded to the
    full BZ here: they are real scalars invariant under the point-group
    action that produced any symmetry-equivalent k, so the IBZ (or full-BZ)
    source set the artifact stored already carries every value a full-BZ
    "minimum over k" query would see -- unfolding would repeat values, not
    add information, for a min-reduction consumer.  A caller that needs a
    specific k's value at a k outside the stored source set must go through
    the same directed-edge table :func:`load_full_bz_links` uses; no
    consumer needs that today.
    """
    nb = int(nb_logical)
    source_full = np.asarray(io.read_slab(
        "source_full_ids", partition_spec=P(None), as_numpy=True))
    n_source = int(source_full.size)
    values = io.read_slab(
        SINGULAR_VALUES_DATASET,
        shape=(n_source, stored_link_steps(io).shape[0], nb),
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
) -> dict[str, object]:
    """Read any non-preloaded artifact tensors through SlabIO and run the mandatory gate."""
    nb = int(nbands)
    nb_storage = band_storage_extent(mesh, nb)
    grid = tuple(int(x) for x in kgrid)
    nk = int(np.prod(grid))
    need_velocity = preloaded_velocity is None
    need_tables = (preloaded_energies is None or preloaded_occupations is None)
    need_links = preloaded_links_state is None
    if need_velocity or need_tables or need_links:
        with SlabIO(str(path), mode="r", mesh=mesh) as io:
            if need_velocity:
                velocity = io.read_slab(
                    VELOCITY_DFT_DATASET,
                    shape=(3, nk, nb_storage, nb_storage),
                    partition_spec=P(None, None, "x", "y"))
            else:
                velocity = preloaded_velocity
            if need_tables:
                energies = io.read_slab(
                    ENERGIES_DATASET,
                    shape=(nk, nb_storage),
                    partition_spec=P(None, ("x", "y")))
                occupations = io.read_slab(
                    OCCUPATIONS_DATASET,
                    shape=(nk, nb_storage),
                    partition_spec=P(None, ("x", "y")))
            else:
                energies = preloaded_energies
                occupations = preloaded_occupations
            if need_links:
                nd = int(stored_link_steps(io).shape[0])
                forward_neighbors = np.asarray(io.read_slab(
                    "full_forward_neighbors",
                    shape=(nk, nd),
                    partition_spec=P(None, None), as_numpy=True), dtype=np.int64)
                links = load_full_bz_links(
                    io, mesh=mesh, nk=nk, nb_storage=nb_storage,
                    nb_logical=nb, nd=nd)
                collapsed_position = None
                if collapsed_axes(grid):
                    collapsed_position = io.read_slab(
                        COLLAPSED_POSITION_DATASET,
                        shape=(3, nk, nb_storage, nb_storage),
                        partition_spec=P(None, None, "x", "y"))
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
        collapsed_position=collapsed_position, head_nbands=head_nbands)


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
) -> None:
    """Stamp mandatory DFT reconstruction gate metrics through SlabIO."""
    required = set(_VELOCITY_GATE_KEYS) | {"passed"}
    missing = required.difference(metrics)
    if missing:
        raise ValueError(f"velocity validation metrics missing {sorted(missing)}")
    with SlabIO(str(path), mode="a", mesh=mesh) as io:
        io.write_attr("velocity_validation_complete", np.int32(1))
        io.write_attr(
            "velocity_validation_passed", np.int32(bool(metrics["passed"])))
        if "band_stop" in metrics:
            io.write_attr("velocity_validation_band_stop",
                          np.int32(int(metrics["band_stop"])))
        for name in _VELOCITY_GATE_KEYS:
            io.write_attr(
                f"velocity_validation_{name}", np.float64(metrics[name]))
        for name in _VELOCITY_DIAGNOSTIC_KEYS:
            if name in metrics:
                io.write_attr(
                    f"velocity_validation_{name}", np.float64(metrics[name]))


def collapsed_axis_position_operators(
    psi_G, *, wfn, sym, geom, gtab_file, emit=print):
    """``Z_a = <m| b_a . r |n>`` on the full BZ for every collapsed k axis.

    One sweep per collapsed axis on the resident file-wedge ``psi_G`` (the
    velocity's own sweep machinery) carries two operators: the position
    sawtooth :func:`common.mtxel_sweep.collapsed_position_operator`, with
    its branch cut at the centre of the largest vacuum gap
    (:func:`common.parallel_transport.collapsed_axis_vacuum_gap`), and the
    window :func:`common.mtxel_sweep.axis_window_operator` over the middle
    ``COLLAPSED_CUT_PROBE_GAP_FRACTION`` of that gap, whose diagonal is each
    band's density at the cut.  The occupied bands' share there is printed
    and refused above ``COLLAPSED_CUT_DENSITY_MAX``
    (``GATE pt_collapsed_axis_cut_density``): a cut through the density
    makes ``Z`` wrong by ``2 pi`` times that share.

    The file-wedge Cartesian vector ``sum_a Z_a b_a-hat`` is unfolded ONCE
    with the polar unfold at ``time_odd=False`` (r is time-even; a mirror
    through the slab flips ``b_a`` and with it ``Z_a``; a wire's C4 mixes
    its two collapsed axes, which an axis-by-axis unfold would drop), then
    each axis is projected back on its ``b_a-hat`` and Hermitised.  Returns
    ``(Z (nk_full, 3, nb_pad, nb_pad), zero on stencil axes; centres (3,)
    with NaN on stencil axes)``.
    """
    import common.timing as timing
    from common.mtxel_sweep import (axis_window_operator,
                                    collapsed_position_operator,
                                    sweep_matrix_elements)
    from symmetry_maps import unfold_file_wedge_polar_matrix
    from common.parallel_transport import (
        COLLAPSED_CUT_DENSITY_MAX, COLLAPSED_CUT_PROBE_GAP_FRACTION,
        collapsed_axes, collapsed_axis_vacuum_gap)

    axes = list(collapsed_axes(wfn.kgrid))
    nb = int(geom.nb_logical)
    B = np.asarray(wfn.bvec, dtype=np.float64) * float(wfn.blat)
    occ = np.asarray(wfn.occs)
    occ = (occ[0] if occ.ndim == 3 else occ)[:, :nb]
    centers = np.full(3, np.nan, dtype=np.float64)
    bhat = {a: jnp.asarray(B[a] / np.linalg.norm(B[a])) for a in axes}
    Z_vec_file = None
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
                box_index=wfn.box_index(k="ibz"),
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
        Z_vec_file = term if Z_vec_file is None else Z_vec_file + term
    if Z_vec_file is None:
        raise ValueError(
            f"kgrid {tuple(int(n) for n in wfn.kgrid)} has no collapsed axis")
    Z_vec = unfold_file_wedge_polar_matrix(sym, Z_vec_file, time_odd=False)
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
                         return_collapsed_position: bool = False):
    """The artifact's velocity stage, from the producer's live sweep.

    The exact DFT velocity ``v = p + i[V_NL, r]`` stays sharded and is
    direction-major'd only inside the SlabIO writer
    (:func:`initialize_parallel_transport_artifact`).  A collapsed k axis (a
    slab normal, a wire's transverse pair) has no k stencil and none is
    fabricated: its connection is the position band matrix
    ``Z_a = <m| b_a . r |n>`` (:func:`collapsed_axis_position_operators`),
    swept on the same resident file-wedge ``psi_G``.
    """
    import common.timing as timing
    from common.parallel_transport import wfn_fingerprint

    position = centers = None
    if collapsed_axes(wfn.kgrid):
        position, centers = collapsed_axis_position_operators(
            psi_G, wfn=wfn, sym=sym, geom=geom, gtab_file=gtab_file,
            emit=emit)
    with timing.section("parallel_transport_velocity"):
        position_dir_major = initialize_parallel_transport_artifact(
            path, wfn=wfn, sym=sym, mesh=mesh, nbands=nbands,
            effective_nspinor=effective_nspinor, bispinor=bispinor,
            velocity_dft_kmajor=velocity_kmajor,
            hubbard_provenance=hubbard_provenance, wfn_path=wfn_path,
            wfn_fingerprint=wfn_fingerprint(wfn),
            vnl_included=vnl_included,
            rcond=rcond, collapsed_position_kmajor=position,
            collapsed_axis_centers=centers,
            velocity_kinetic_kmajor=velocity_kinetic,
            return_position_dir_major=bool(return_collapsed_position))
    if return_collapsed_position:
        return position_dir_major
    return None


def complete_parallel_transport(path, *, wfn, sym, mesh, nbands, bispinor,
                                batched_route, eigh_backend,
                                rcond, velocity_only, atol, rtol,
                                report, head_nbands=None,
                                preloaded_velocity_kmajor=None,
                                preloaded_collapsed_position=None) -> None:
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

    if velocity_only:
        log.info("  DFT velocity-only parallel-transport artifact: no "
                 "links, no connection, no validation (--parallel-transport"
                 "-velocity-only).")
        log.info(f"\nWrote DFT-velocity-only parallel-transport data to {path}")
        return
    with timing.section("parallel_transport_links"):
        links_state = write_parallel_transport_artifact(
            path, wfn=wfn, sym=sym, mesh=mesh, nbands=nbands,
            bispinor=bispinor, batched_route=batched_route,
            eigh_backend=eigh_backend, rcond=rcond,
            return_links_state=True,
            preloaded_collapsed_position=preloaded_collapsed_position)
    with timing.section("parallel_transport_validation"):
        nb_int = int(nbands)
        nb_storage = band_storage_extent(mesh, nb_int)
        nk_full = int(sym.nk_tot)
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
        metrics = validate_parallel_transport_artifact(
            path, mesh=mesh, kgrid=wfn.kgrid, nbands=nbands,
            bvec_cart=np.asarray(wfn.bvec) * float(wfn.blat),
            atol=atol, rtol=rtol, head_nbands=head_nbands,
            preloaded_links_state=links_state,
            preloaded_energies=en_np,
            preloaded_occupations=occ_np,
            preloaded_velocity=preloaded_velocity)
        del preloaded_velocity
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
