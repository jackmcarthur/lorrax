"""Route-G orbit packing, G-plane geometry, and Stage-0 host-streaming kernels.

L1 submodule of the route-G μ-batch ζ-fit stack (see
``docs/architecture/zeta_fit_mubatch.md``).  Depends strictly downhill on
:mod:`isdf.zstore` (zero back-edges to :mod:`isdf.zeta_mubatch`).
"""
from __future__ import annotations
import lxkit

import time
import weakref
from functools import partial
from typing import NamedTuple

import numpy as np
import jax
from lxkit import ordered_psum
import jax.numpy as jnp
from jax import shard_map
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from common import timing
from common.log import get_logger
from common.wfn_transforms import _plane_geometry
from file_io._collective_io_guard import CollectiveIOGuard
from file_io._rank_local_scratch import SerialLane, _get_shared_io_pool
from runtime.padding import padded_axis
from isdf.zstore import (
    _XY,
    _compile_phase,
    _kernel_cache,
    _mesh_id,
    _mesh_size,
    _zero_program,
)

log = get_logger(__name__)

def _route_g_caps(psi_source: str, room_bytes: float | int | None) -> tuple[int, int]:
    """Return ``(xb_cap, psi_cap)`` in bytes for Stage-0 band chunking."""
    from runtime.tiles import TILE_BYTES, scaled_tile_bytes
    if room_bytes is None:
        xb_cap = TILE_BYTES // 8
        psi_cap = (TILE_BYTES // 8) if psi_source == 'host' else (TILE_BYTES // 4)
        return max(1, int(xb_cap)), max(1, int(psi_cap))
    rb = max(0.0, float(room_bytes))
    tile_b = scaled_tile_bytes(rb)
    xb_cap = max(1, min(int(0.0625 * rb), 1 << 30)) if rb > 0.0 else max(1, tile_b // 8)
    if psi_source == 'host':
        # Keep host H2D strips <= 256 MiB while still shrinking under tight room_bytes.
        psi_cap = min(256 << 20, max(1, tile_b // 8))
    else:
        psi_cap = max(1, min(int(0.125 * rb), 4 << 30)) if rb > 0.0 else max(1, tile_b // 4)
    return xb_cap, psi_cap


def route_g_parent_chunk_width(
    *,
    n_src: int,
    n_pc: int,
    ns: int,
    b: int,
    ngk_l: int,
    nb_tot: int,
    psi_source: str = 'resident',
    room_bytes: float | int | None = None,
    min_nb_cap: int = 32,
) -> int:
    """Return k-chunked ``n_pc_eff <= min(n_src, n_pc)`` avoiding ``nb_cap < min_nb_cap`` starvation."""
    n_src_i = max(1, int(n_src))
    n_pc_i = max(1, min(int(n_pc), n_src_i))
    target_nb = min(max(1, int(nb_tot)), max(1, int(min_nb_cap)))
    if n_pc_i <= 1 or target_nb <= 1:
        return n_pc_i
    xb_cap, psi_cap = _route_g_caps(psi_source, room_bytes)
    xb_per_k = max(1, 16 * int(ns) * int(b))
    psi_per_k = max(1, 16 * int(ns) * max(1, int(ngk_l)))
    nb_cap_cur = min(xb_cap // (n_pc_i * xb_per_k), psi_cap // (n_pc_i * psi_per_k))
    if nb_cap_cur >= target_nb:
        return n_pc_i
    k_max = max(1, min(xb_cap // (target_nb * xb_per_k), psi_cap // (target_nb * psi_per_k)))
    if k_max >= n_pc_i:
        return n_pc_i
    n_chunks = -(-n_src_i // k_max)
    return max(1, min(n_pc_i, -(-n_src_i // n_chunks)))


def route_g_band_chunk_widths(
    *,
    n_pc: int,
    ns: int,
    b: int,
    ngk_l: int,
    nb_tot: int,
    nb_l_split: int | None = None,
    nb_r_tot: int | None = None,
    nb_chunk: int | None = None,
    equal_windows: bool = False,
    split_lr_psi: bool = False,
    psi_source: str = 'resident',
    room_bytes: float | int | None = None,
) -> tuple[int, int]:
    """Return ``(nb_c_1, nb_c_2)`` Stage-0 band-chunk widths matching :func:`make_route_g_kernel`.

    Caps ``nb_cap`` by both ``X_B`` (``<= tile_b // 8``) and ``psi_c``:
    ``<= tile_b // 4`` on device/resident paths (scaling with ``scaled_tile_bytes(room_bytes)``
    when ``room_bytes`` is provided), or ``<= min(256 MiB, tile_b // 8)`` when
    ``psi_source == 'host'`` (128 MiB default when ``room_bytes is None``) so 2 in-flight
    async H2D chunks + ``conj(psi_c)`` stay bounded.
    """
    xb_per_band = max(1, 16 * int(n_pc) * int(ns) * int(b))
    psi_per_band = max(1, 16 * int(n_pc) * int(ns) * max(1, int(ngk_l)))
    if nb_chunk is None:
        xb_cap, psi_cap = _route_g_caps(psi_source, room_bytes)
        nb_cap = max(1, min(xb_cap // xb_per_band, psi_cap // psi_per_band))
    else:
        nb_cap = max(1, int(nb_chunk))
    if split_lr_psi:
        nb_l = max(1, int(nb_tot))
        nb_r = max(1, int(nb_r_tot if nb_r_tot is not None else nb_tot))
        return min(nb_l, nb_cap), min(nb_r, nb_cap)
    nb_t = max(1, int(nb_tot))
    if (not equal_windows and nb_l_split is not None
            and 0 < int(nb_l_split) < nb_t):
        nbl = int(nb_l_split)
        nbr = nb_t - nbl
        return min(nbl, nb_cap), min(nbr, nb_cap)
    w = min(nb_t, nb_cap)
    return w, w



# ---------------------------------------------------------------------------
# Route G: the pair GEMM in G space, one all-to-all to the μ owners, planes
# on the owner (docs/architecture/zeta_fit_mubatch.md, "Route G")
# ---------------------------------------------------------------------------

class OwnerOrbitBatches(NamedTuple):
    """μ batches whose every owner (``c`` slots per rank) holds whole orbits."""
    mu: np.ndarray            # (n_batch, P·c) packed centroid per slot, −1 pad
    left_perm: np.ndarray     # (n_batch, P, n_rows, c) owner-local source slot
    left_L: np.ndarray        # (n_batch, P, n_rows, c, 3) lattice wrap
    c: int
    n_batch: int
    slot_of_packed: np.ndarray  # (μ_pad,) store slot β·P·c + p·c + j, −1 pad

    @property
    def b(self) -> int:
        return int(self.mu.shape[1])


def _x_local_orbit_layout(plan, packing, mu_pad: int, n_ranks: int):
    """Return ``(px, py, sub_packings)`` when orbits stay within ``'x'`` shards.

    When every unfold orbit sits inside a single ``'x'`` shard of
    ``plan.mesh_xy`` (true for every :class:`PackedCentroidBasis` layout with
    ``px > 1``), assigning x-shard ``rx``'s orbit bins exclusively to ranks
    ``rx * py + [0, py)`` makes ``ZStore`` face-layout reads 100% x-local:
    :func:`_face_slots_to_packed` becomes a pure rank-local gather with zero
    inter-node ``'x'`` all-to-alls.
    """
    mesh = getattr(plan, 'mesh_xy', None)
    if mesh is None:
        return None
    px, py = int(mesh.shape['x']), int(mesh.shape['y'])
    if px <= 1 or px * py != int(n_ranks) or int(mu_pad) % px != 0:
        return None
    mu_x = int(mu_pad) // px
    members, _, _ = packing
    if not members:
        return None
    per_x: list[list[np.ndarray]] = [[] for _ in range(px)]
    for m in members:
        rx = int(m[0]) // mu_x
        if rx < 0 or rx >= px or np.any(m // mu_x != rx):
            return None
        per_x[rx].append(m)
    sub_packings = []
    for groups in per_x:
        if not groups:
            sub_packings.append(None)
            continue
        sizes_x = np.asarray([len(g) for g in groups], dtype=np.int64)
        by_size_x = sorted(range(len(groups)),
                           key=lambda i: (-int(sizes_x[i]), int(groups[i][0])))
        sub_packings.append((groups, sizes_x, by_size_x))
    return px, py, sub_packings



def _pack_x_local_shape(sub_packings, py: int, c_target: int):
    """Run LPT per x-shard and return ``(parts, n_batch, width)``."""
    from gw.centroid_k_unfold import _partition_orbit_bins
    parts = []
    n_batch = 1
    width = 1
    for sub in sub_packings:
        if sub is None:
            parts.append(None)
            continue
        owner_x, loads_x, w_x = _partition_orbit_bins(sub, 1, max(1, int(c_target)))
        parts.append((owner_x, loads_x, int(w_x)))
        n_batch = max(n_batch, -(-len(loads_x) // py))
        width = max(width, int(w_x))
    return parts, int(n_batch), int(width)


def owner_orbit_batches(plan, mu_pad: int, n_ranks: int, *, c_target: int):
    """Whole-orbit bins of about ``c_target`` (one per owner), ``P`` bins a batch.

    The owner unfolds the left endpoint of its pair projectors inside its own
    bin, so a bin must hold whole orbits
    (:func:`gw.centroid_k_unfold.orbit_mu_batches` with one rank).  Empty
    bins pad the last batch.  When every unfold orbit sits inside a single
    ``'x'`` shard of ``plan.mesh_xy``, each x-shard's bins are assigned only
    to ranks in that x-shard so ``ZStore`` face-layout reads need zero ``'x'``
    all-to-alls.
    """
    from gw.centroid_k_unfold import (_unfold_orbit_packing, mu_batch_tables,
                                      orbit_mu_batches)
    P_ = int(n_ranks)
    mu_pad_i = int(mu_pad)
    if getattr(plan, 'n_centroid_packed', None) == mu_pad_i:
        packing = _unfold_orbit_packing(plan)
        x_layout = _x_local_orbit_layout(plan, packing, mu_pad_i, P_)
    else:
        x_layout = None
    if x_layout is not None:
        px, py, sub_packings = x_layout
        parts, n_batch, c = _pack_x_local_shape(sub_packings, py, c_target)
        mu_bins = np.full((n_batch, P_, c), -1, dtype=np.int32)
        for rx, (sub, part) in enumerate(zip(sub_packings, parts)):
            if sub is None or part is None:
                continue
            groups_x, _, _ = sub
            owner_x, loads_x, _ = part
            for k in range(len(loads_x)):
                mem = np.sort(np.concatenate(
                    [groups_x[g] for g in np.flatnonzero(owner_x == k)]))
                beta, ry = divmod(k, py)
                mu_bins[beta, rx * py + ry, :mem.size] = mem
        lp_flat, lL_flat, _ = mu_batch_tables(plan, mu_bins.reshape(n_batch * P_, c))
        n_rows = int(lp_flat.shape[1])
        mu = mu_bins.reshape(n_batch, P_ * c)
        slot_of_packed = np.full((mu_pad_i,), -1, dtype=np.int32)
        flat_mu = mu.reshape(-1)
        hit = flat_mu >= 0
        slot_of_packed[flat_mu[hit]] = np.flatnonzero(hit).astype(np.int32)
        return OwnerOrbitBatches(
            mu=mu,
            left_perm=lp_flat.reshape(n_batch, P_, n_rows, c).astype(np.int32),
            left_L=lL_flat.reshape(n_batch, P_, n_rows, c, 3).astype(np.int32),
            c=c, n_batch=n_batch,
            slot_of_packed=slot_of_packed)
    bins = orbit_mu_batches(plan, mu_pad_i, 1, b_target=max(1, int(c_target)))
    c = int(bins.b)
    n_bins = int(bins.n_batch)
    n_batch = -(-n_bins // P_)
    pad = n_batch * P_ - n_bins
    n_rows = int(bins.left_perm.shape[1])
    mu = np.concatenate([bins.mu, np.full((pad, c), -1, bins.mu.dtype)])
    lp = np.concatenate([bins.left_perm, np.broadcast_to(
        np.arange(c, dtype=bins.left_perm.dtype), (pad, n_rows, c))])
    lL = np.concatenate([bins.left_L, np.zeros((pad, n_rows, c, 3), bins.left_L.dtype)])
    return OwnerOrbitBatches(
        mu=mu.reshape(n_batch, P_ * c),
        left_perm=lp.reshape(n_batch, P_, n_rows, c).astype(np.int32),
        left_L=lL.reshape(n_batch, P_, n_rows, c, 3).astype(np.int32),
        c=c, n_batch=n_batch,
        slot_of_packed=np.asarray(bins.packed_to_slot(mu_pad_i), dtype=np.int32))


_BEST_ORBIT_BATCHES_CACHE: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def best_owner_orbit_batches(plan, mu_pad: int, n_ranks: int, *, c_max: int):
    """The whole-orbit batching with the least padded work, bins of at most ``c_max``.

    Bins hold whole orbits, so the planned ``c = b/P`` can pack badly (CrI3
    8x8 P16, p4r_cri3_p16: c = 19 packs 8 batches of 18-slot bins, c = 12
    the same 8 batches of 12).  Each candidate c ≤ ``c_max`` is packed and
    costed ``n_batch·(c + 1)``: a batch pays its per-centroid owner work plus
    about one centroid's worth of fixed cost (collectives, launches).  The
    planner floors ``c_max`` at the widest orbit
    (``gw.gflat_memory_model.plan_zeta_route_g``, ``MuBatchPlan.min_c``), so
    every bin fits ``c_max`` and the plan prices the widest batch that runs
    (CrI3 24x24 P36: 12-member orbits make the batch 432, not the 36 of
    c_max = 1).
    The shape search runs the same LPT partition on orbit metadata, skipping
    provably equivalent capacities ``c' in [width, c]`` (monotonicity of LPT
    bin counts implies identical placement and width) and stopping at the
    widest orbit, then materializes endpoint/wrap tables only at the winning
    width.
    """
    c_top = max(1, int(c_max))
    if c_top == 1:
        return owner_orbit_batches(plan, mu_pad, n_ranks, c_target=1)
    from gw.centroid_k_unfold import _partition_orbit_bins, _unfold_orbit_packing
    packing = _unfold_orbit_packing(plan)
    _, sizes, _ = packing
    x_layout = (_x_local_orbit_layout(plan, packing, int(mu_pad), int(n_ranks))
                if getattr(plan, 'n_centroid_packed', None) == int(mu_pad) else None)
    x_key = (x_layout[0], x_layout[1]) if x_layout is not None else None
    sub_key = (int(mu_pad), int(n_ranks), c_top, int(sizes.size), int(sizes.sum()), x_key)
    try:
        plan_cache = _BEST_ORBIT_BATCHES_CACHE.get(plan)
    except TypeError:
        plan_cache = None
    if plan_cache is not None:
        hit = plan_cache.get(sub_key)
        if hit is not None:
            return hit
    max_orbit = int(sizes.max()) if sizes.size else 1
    min_c = min(c_top, max_orbit)
    best = None
    c = c_top
    while c >= min_c:
        if x_layout is not None:
            _, py, sub_packings = x_layout
            _, n_batch, width = _pack_x_local_shape(sub_packings, py, c)
        else:
            _, loads, width = _partition_orbit_bins(packing, 1, c)
            n_batch = -(-len(loads) // int(n_ranks))
        if not (best is not None and width > c_top):
            cost = n_batch * (width + 1)
            if best is None or cost < best[0]:
                best = (cost, c)
        # Every c' in [width, c] yields the identical LPT bin count and loads.
        c = min(c - 1, int(width) - 1)
    result = owner_orbit_batches(plan, mu_pad, n_ranks, c_target=best[1])
    try:
        plan_cache = _BEST_ORBIT_BATCHES_CACHE.get(plan)
        if plan_cache is None:
            if len(_BEST_ORBIT_BATCHES_CACHE) >= 32:
                _BEST_ORBIT_BATCHES_CACHE.pop(next(iter(_BEST_ORBIT_BATCHES_CACHE)), None)
            plan_cache = {}
            _BEST_ORBIT_BATCHES_CACHE[plan] = plan_cache
        if len(plan_cache) >= 32:
            plan_cache.pop(next(iter(plan_cache)))
        plan_cache[sub_key] = result
    except TypeError:
        # Non-weakrefable or unhashable test stubs (e.g. SimpleNamespace) skip the weakref cache.
        pass
    return result


def typed_child_G_tables(plan, *, fft_grid, lattice, sphere_par, gvec_child,
                         ngk_child, k_child):
    """The r-space typed ψ action (:func:`symmetry_maps.unfold_wavefunction_local`)
    as G-space tables, its exact Fourier image.

    The typed child is ``ψ_k(x) = U_k T[ψ_p(S x − t)]`` with the snapped
    offset ``t = round(M·S·τ)/M`` on the centroid ``lattice`` ``M`` the plan's
    centroid permutation was built on (the FFT grid ``N`` for box cells;
    ``plan.lattice``), so on the child's
    sphere ``c_k(G') = U_k T[c_p(G) e^{-2πi (k̄+G)·t}]`` with
    ``S^T(k̄+G) = ±(k + G')`` (+ unitary, − antiunitary rows, where T
    conjugates).  ``sphere_par (n_parent, ngk_par)`` is the parents' sphere
    index (slot → flat box cell, ``≥ N_r`` on a pad slot;
    :func:`common.gvec_fft_box.build_sphere_box_index`).  Returns ``(pslot
    (nk, ngk_c) int32`` parent slot of each child slot (``ngk_par`` for pad
    slots), ``phase (nk, ngk_c)`` ``e^{-2πi (k̄+G)·t}``, ``anti (nk,) bool)``.
    """
    fg = np.asarray(fft_grid, dtype=np.int64)
    tg = np.asarray(lattice, dtype=np.int64)
    S_all = np.asarray(plan.spatial_ops, dtype=np.int64)
    tau = np.asarray(plan.translations, dtype=np.float64) / (2.0 * np.pi)
    n_sym = int(plan.n_sym_spatial)
    kp = np.asarray(plan.k_parent_frac, dtype=np.float64)
    kc = np.asarray(k_child, dtype=np.float64)
    gvc = np.asarray(gvec_child, dtype=np.int64)
    nk, ngk_c = int(gvc.shape[0]), int(gvc.shape[1])
    sph = np.asarray(sphere_par, dtype=np.int64)
    n_par, ngk_par = (int(v) for v in sph.shape)
    N = int(np.prod(fg))
    box = np.full((n_par, N), ngk_par, dtype=np.int64)      # flat cell → slot
    for p_ in range(n_par):
        live_p = sph[p_] < N
        box[p_, sph[p_][live_p]] = np.flatnonzero(live_p)
    pslot = np.full((nk, ngk_c), ngk_par, dtype=np.int32)
    phase = np.zeros((nk, ngk_c), dtype=np.complex128)
    anti = np.zeros(nk, dtype=bool)
    for k in range(nk):
        p, s = int(plan.irr_idx[k]), int(plan.sym_idx[k])
        S = S_all[s % n_sym]
        anti[k] = s >= n_sym
        t = np.rint(tg * (S @ tau[s % n_sym])) / tg
        live = np.arange(ngk_c) < int(ngk_child[k])
        K = (kc[k][None, :] + gvc[k]) * (-1.0 if anti[k] else 1.0)   # = S^T (k̄+G)
        kg = np.linalg.solve(S.T.astype(np.float64), K.T).T            # k̄ + G
        G = np.rint(kg - kp[p][None, :]).astype(np.int64)
        if np.max(np.abs((kg - kp[p]) - G)[live], initial=0.0) > 1e-6:
            raise ValueError(f"typed_child_G_tables: child k={k} is not an image "
                             f"of parent {p} under row {s}")
        flat = (((G % fg) * np.array([fg[1] * fg[2], fg[2], 1])).sum(-1))
        sl = box[p][flat]
        if np.any(sl[live] >= int(ngk_par)):
            raise ValueError(f"typed_child_G_tables: child k={k} has a G outside "
                             f"parent {p}'s sphere")
        pslot[k] = np.where(live, sl, int(ngk_par))
        phase[k] = np.where(live, np.exp(-2j * np.pi * ((kp[p] + G) @ t)), 0.0)
    return pslot, phase, anti


def zeta_plane_tables(gvec_components, ngk_per_q, fft_grid, axis, g_axis):
    """The ζ sphere as a cylinder: its in-plane columns ``zc`` (union over the
    stored q), its axis values ``za`` (mod ``n_a``), and per ``(q, slot)`` the
    flat index ``col·n_za + a`` into ``(zc, za)``, at the store's G-tile
    carrier width (pad slots index 0; ``ngk`` masks them downstream)."""
    n_a, (n_b, n_c), (b_ax, c_ax) = _plane_geometry(fft_grid, axis)
    gv = np.asarray(gvec_components, dtype=np.int64)          # (Q, 3, ngk)
    live = np.arange(gv.shape[-1])[None, :] < np.asarray(ngk_per_q)[:, None]
    col = (gv[:, b_ax] % n_b) * n_c + gv[:, c_ax] % n_c
    ga = gv[:, axis] % n_a
    zc, zc_i = np.unique(np.where(live, col, col[:, :1]), return_inverse=True)
    za, za_i = np.unique(np.where(live, ga, ga[:, :1]), return_inverse=True)
    flat = np.where(live, zc_i.reshape(col.shape) * za.size + za_i.reshape(ga.shape), 0)
    flat32 = flat.astype(np.int32, copy=False)
    pad_g = int(g_axis.carrier) - int(flat32.shape[1])
    if pad_g > 0:
        flat32 = np.pad(flat32, ((0, 0), (0, pad_g)))
    return zc.astype(np.int32), za.astype(np.int32), np.ascontiguousarray(flat32)


def _spin_sandwich(U, d):
    """``(U ⊗ Ū) d`` on the two spin axes (0 and 3) of ``d (s, x, m, s', j)``.

    Written as ``ns²`` elementwise terms rather than an einsum: with a
    contraction length of ``ns`` (2 or 4) XLA lowers the einsum to eight tiny
    cuBLAS GEMMs per child k, whereas the elementwise form fuses into the
    surrounding gathers (docs/dev/QUALITY_PATTERNS.md §11).
    """
    ns = int(d.shape[0])
    Uc = jnp.conj(U)
    left = jnp.stack([sum(U[a, c] * d[c] for c in range(ns)) for a in range(ns)])
    return jnp.stack([sum(left[:, :, :, e] * Uc[b, e] for e in range(ns))
                      for b in range(ns)], axis=3)


def _prepare_route_g_planes_spec(
    *, mesh: Mesh, kgrid, fft_grid, ns: int, b: int,
    q_sel, q_axis, q_neg, qvec_frac, n_col: int, n_s: int,
    plane_from_col, n_pg: int, axis: int, n_src: int, vertices=(0,),
    c_out: int | None = None, n_blk: int = 1, k_chunk: int | None = None,
    vertex_terms=None, equal_windows: bool = False,
    zc_static=None, stop_at: str | None = None,
):
    """Prepare shared Stages 1-4 static geometry, FFT plans, and cache key."""
    from isdf.core import _conv_kpair_static_gamma, _is_fft_negation
    from common.fft_helpers import make_fused_conv_kplane
    from common.fourier_plan import LocalFourierPlan
    from common.gamma_matrices import gamma_perm_phase
    from ffi.fft import (
        kconv_plane_supports_equal_windows,
        kconv_plane_supports_in_kernel_qsel,
    )
    from runtime.tiles import TILE_BYTES

    P_ = _mesh_size(mesh)
    if b % P_:
        raise ValueError(f"make_route_g_kernel: batch {b} must be a multiple of P={P_}")
    c = b // P_
    c_out = c if c_out is None else int(c_out)
    if not 1 <= c_out <= c:
        raise ValueError(f"make_route_g_kernel: c_out {c_out} must be in [1, c={c}]")
    n_ch = -(-c // c_out)
    n_src = int(n_src)
    nk = int(np.prod(kgrid))
    N = int(np.prod(fft_grid))
    n_a, (n_b, n_c), (b_ax, c_ax) = _plane_geometry(fft_grid, axis)
    ps = n_b * n_c
    pl_ax = padded_axis(n_a, int(n_pg), name="route-G plane groups")
    n_blk = int(n_blk)
    n_gb = -(-(pl_ax.carrier // int(n_pg)) // n_blk)      # plane groups per block
    n_pb = n_gb * int(n_pg)                              # planes per block
    q_sel = np.asarray(q_sel, dtype=np.int32)
    Q = int(q_axis.logical)
    q_neg = None if q_neg is None else np.asarray(q_neg, dtype=np.int32)
    qv = np.asarray(qvec_frac, dtype=np.float64)
    vertices = tuple(int(v) for v in vertices)
    if not vertices or any(v not in (0, 1, 2, 3) for v in vertices):
        raise ValueError(f"make_route_g_kernel: vertices {vertices} must be μ_L in 0..3")
    equal_windows = bool(equal_windows)
    n_lr = 1 if equal_windows else 2
    fft_close = (q_neg is not None) and _is_fft_negation(q_neg, kgrid)
    in_kernel_close = (stop_at != 'kconv') and fft_close
    # Gate Mode-6 equal_windows and in-kernel q_sel on backend capability (CUDA mathdx
    # and ROCm kdft Mode 6 LRX_EQ_WIN=1 both support equal_windows natively; in-kernel
    # q_sel stays CUDA-only) while Stage 0 / cylinder / plane_fft retain n_lr=1 savings.
    kplane_equal_windows = equal_windows and kconv_plane_supports_equal_windows(mesh, kgrid, ns=ns)
    in_kernel_qsel = (
        q_sel if (stop_at != 'kconv' and (q_neg is None or fft_close)
                  and kconv_plane_supports_in_kernel_qsel(mesh, kgrid))
        else None
    )
    if vertex_terms is None:
        vertex_terms = tuple(((1.0, v, v),) for v in vertices)
    vertex_terms = tuple(tuple((complex(w), int(i), int(j)) for w, i, j in t)
                         for t in vertex_terms)
    if len(vertex_terms) != len(vertices):
        raise ValueError("make_route_g_kernel: one vertex_terms entry per channel")
    pairs = sorted({(i, j) for t in vertex_terms for _, i, j in t})
    pair_batches = [pairs[k:k + 4] for k in range(0, len(pairs), 4)]
    batch_kernels = []
    for pb in pair_batches:
        vspecs = []
        for i, j in pb:
            p_i, ph_i = _conv_kpair_static_gamma(None if i == 0 else gamma_perm_phase(i), ns)
            p_j, ph_j = _conv_kpair_static_gamma(None if j == 0 else gamma_perm_phase(j), ns)
            vspecs.append((p_i, ph_i, p_j, ph_j))
        if len(pb) == 1:
            p_i, ph_i, p_j, ph_j = vspecs[0]
            kfn = make_fused_conv_kplane(
                mesh, kgrid, ns, perm_l=p_i, phase_l=ph_i, perm_r=p_j, phase_r=ph_j,
                close_conj=in_kernel_close, equal_windows=kplane_equal_windows, q_sel=in_kernel_qsel)
        else:
            kfn = make_fused_conv_kplane(
                mesh, kgrid, ns, vertices=vspecs,
                close_conj=in_kernel_close, equal_windows=kplane_equal_windows, q_sel=in_kernel_qsel)
        batch_kernels.append((pb, kfn))
    n_v = len(vertices)
    ib = (np.arange(ps) // n_c).astype(np.float64)
    ic = (np.arange(ps) % n_c).astype(np.float64)
    pfc = np.asarray(plane_from_col, dtype=np.int32).reshape(ps)
    plane_fft = LocalFourierPlan((n_b, n_c), (-2, -1), sign=-1, norm='backward',
                                 in_gather=(pfc, n_col), mesh=mesh)
    zc_compact = None
    adj_out_support = None
    if zc_static is not None:
        zc_np = np.asarray(zc_static, dtype=np.int32).reshape(-1)
        zc_b = np.unique(zc_np // n_c)
        zc_c = np.unique(zc_np % n_c)
        if zc_b.size < n_b or zc_c.size < n_c:
            adj_out_support = {-2: zc_b, -1: zc_c}
            b_pos = np.searchsorted(zc_b, zc_np // n_c)
            c_pos = np.searchsorted(zc_c, zc_np % n_c)
            zc_compact = (b_pos * zc_c.size + c_pos).astype(np.int32)
    adj_plane_fft = LocalFourierPlan((n_b, n_c), (-2, -1), sign=-1, norm='backward',
                                     out_support=adj_out_support, mesh=mesh)
    cyl_budget = TILE_BYTES // 4
    cy_per_k = max(1, 16 * int(ns) * (n_lr * int(c_out)) * int(ns) * int(n_col) * int(n_s))
    fa_per_k = max(1, 16 * int(n_pb) * int(ns) * (n_lr * int(c_out)) * int(ns) * int(n_col))
    if k_chunk is None:
        fit_k = nk if nk * cy_per_k <= cyl_budget else max(1, min(nk, int(cyl_budget // (cy_per_k + fa_per_k))))
    else:
        fit_k = max(1, min(nk, int(k_chunk)))
    n_kch = -(-nk // fit_k)
    k_ch = -(-nk // n_kch)
    k0s = np.minimum(np.arange(n_kch, dtype=np.int32) * k_ch, nk - k_ch).astype(np.int32)
    spec_key = (
        _mesh_id(mesh), tuple(kgrid), tuple(fft_grid), int(ns), int(b),
        hash(q_sel.tobytes()), q_axis,
        None if q_neg is None else hash(q_neg.tobytes()), hash(qv.tobytes()),
        int(n_col), int(n_s), hash(pfc.tobytes()), int(n_pg), int(axis), int(n_src),
        vertices, vertex_terms, int(c_out), int(n_blk), int(TILE_BYTES), int(k_ch),
        equal_windows, kplane_equal_windows, in_kernel_qsel is not None,
        None if zc_compact is None else hash(zc_compact.tobytes()), stop_at,
    )
    return dict(
        P_=P_, c=c, c_out=c_out, n_ch=n_ch, n_src=n_src, ns=int(ns), nk=nk, N=N,
        n_a=n_a, n_b=n_b, n_c=n_c, b_ax=b_ax, c_ax=c_ax, ps=ps,
        n_pg=int(n_pg), n_blk=n_blk, n_gb=n_gb, n_pb=n_pb,
        q_sel=q_sel, Q=Q, q_neg=q_neg, qv=qv, vertices=vertices,
        vertex_terms=vertex_terms, equal_windows=equal_windows,
        kplane_equal_windows=kplane_equal_windows, n_lr=n_lr,
        in_kernel_close=in_kernel_close, in_kernel_qsel=in_kernel_qsel,
        batch_kernels=batch_kernels, n_v=n_v, ib=ib, ic=ic,
        plane_fft=plane_fft, adj_plane_fft=adj_plane_fft,
        zc_compact=zc_compact, adj_out_support=adj_out_support,
        n_col=int(n_col), n_s=int(n_s), axis=int(axis),
        cyl_budget=cyl_budget, cy_per_k=cy_per_k,
        n_kch=n_kch, k_ch=k_ch, k0s=k0s, stop_at=stop_at,
        spec_key=spec_key,
    )


def _build_route_g_planes_local(spec: dict):
    """Stages 1-4 owner-local body shared by :func:`make_route_g_kernel` and :func:`make_route_g_planes_kernel`."""
    c = spec['c']
    c_out = spec['c_out']
    n_ch = spec['n_ch']
    n_src = spec['n_src']
    ns = spec['ns']
    nk = spec['nk']
    N = spec['N']
    n_a = spec['n_a']
    n_b = spec['n_b']
    n_c = spec['n_c']
    b_ax = spec['b_ax']
    c_ax = spec['c_ax']
    ps = spec['ps']
    n_pg = spec['n_pg']
    n_blk = spec['n_blk']
    n_gb = spec['n_gb']
    n_pb = spec['n_pb']
    q_sel = spec['q_sel']
    Q = spec['Q']
    q_neg = spec['q_neg']
    qv = spec['qv']
    vertex_terms = spec['vertex_terms']
    equal_windows = spec['equal_windows']
    kplane_equal_windows = spec['kplane_equal_windows']
    n_lr = spec['n_lr']
    in_kernel_close = spec['in_kernel_close']
    in_kernel_qsel = spec['in_kernel_qsel']
    batch_kernels = spec['batch_kernels']
    n_v = spec['n_v']
    ib = spec['ib']
    ic = spec['ic']
    plane_fft = spec['plane_fft']
    adj_plane_fft = spec['adj_plane_fft']
    zc_compact = spec['zc_compact']
    adj_out_support = spec['adj_out_support']
    n_col = spec['n_col']
    n_s = spec['n_s']
    axis = spec['axis']
    cyl_budget = spec['cyl_budget']
    cy_per_k = spec['cy_per_k']
    n_kch = spec['n_kch']
    k_ch = spec['k_ch']
    k0s = spec['k0s']
    stop_at = spec['stop_at']

    def _planes_local(D, kvecs, cyl, zt, unf, lt):
        ci, cax = cyl
        zc, za, zflat = zt
        irr, sym, anti, U, pslot, phase, kch = unf
        lperm, lL = lt[0][0], lt[1][0]                    # this owner's orbits
        n_g = int(zflat.shape[-1])
        ngk1 = int(D.shape[-1])
        D = D.reshape(n_src, ns, n_lr, c, ns, ngk1)

        # Dense FP64 Tensor-Core GEMM axial transform onto the planes, one block at a time.
        pa_all = jnp.exp(-2j * jnp.pi * cax.astype(jnp.float64)[:, None]
                         * jnp.arange(n_blk * n_pb)[None, :] / n_a)
        pa_all = pa_all * (jnp.arange(n_blk * n_pb) < n_a)[None, :]
        n_zc, n_za = int(zc.shape[0]), int(za.shape[0])
        q_bc = jnp.asarray(qv[:, (b_ax, c_ax)], dtype=jnp.float64)
        zc_idx = zc if zc_compact is None else jnp.asarray(zc_compact, dtype=jnp.int32)
        adj_flat_dim = (int(adj_out_support[-2].size * adj_out_support[-1].size)
                        if adj_out_support is not None else ps)

        # Compose parent->child sphere map (pslot) and child sphere->cylinder map (ci)
        # once per child k so batched unfolding gathers D directly onto the cylinder
        # without materializing intermediate ngk_c or zero-padded copies.
        ngk_c = int(pslot.shape[-1])
        n_cs = int(n_col) * int(n_s)
        pslot_pad = jnp.concatenate(
            [jnp.clip(pslot, 0, ngk1 - 1),
             jnp.full((nk, 1), ngk1 - 1, dtype=pslot.dtype)], axis=1)
        phase_pad = jnp.concatenate(
            [jnp.conj(phase), jnp.zeros((nk, 1), dtype=phase.dtype)], axis=1)
        ci_flat = jnp.clip(ci, 0, ngk_c).reshape(nk, n_cs)
        cyl_pslot = jnp.take_along_axis(pslot_pad, ci_flat, axis=1)
        cyl_phase = jnp.take_along_axis(phase_pad, ci_flat, axis=1)

        # Hoist the unfolded cylinder across plane blocks when n_blk > 1 and
        # holding cy_all fits within the byte budget (or replaces D when n_ch == 1).
        cy_all_bytes = nk * cy_per_k
        d_bytes = 16 * int(n_src) * int(ns) * (n_lr * int(c)) * int(ns) * int(ngk1)
        hoist_cyl = (n_blk > 1) and (
            cy_all_bytes <= cyl_budget or (n_ch == 1 and cy_all_bytes <= d_bytes)
        )

        def _axial_forward(cy, bi):
            """Transform cylinder ``cy (k, ns, n_lr*c_out, ns, n_col, n_s)`` -> ``Fa (k, n_pb, ...)``."""
            pa = jax.lax.dynamic_slice_in_dim(pa_all, bi * n_pb, n_pb, axis=1)
            return jnp.einsum('kasbcj,jp->kpasbc', cy, pa)

        def unfold_chunk(lperm_c, lL_c, k0):
            """Typed unfold of ``k_ch`` child k-points from ``k0`` directly onto the cylinder."""
            p = jax.lax.dynamic_slice_in_dim(irr, k0, k_ch, axis=0)
            s_ = jax.lax.dynamic_slice_in_dim(sym, k0, k_ch, axis=0)
            anti_k = jax.lax.dynamic_slice_in_dim(anti, k0, k_ch, axis=0)
            U_k = jax.lax.dynamic_slice_in_dim(U, k0, k_ch, axis=0)
            ps_k = jax.lax.dynamic_slice_in_dim(cyl_pslot, k0, k_ch, axis=0)
            ph_k = jax.lax.dynamic_slice_in_dim(cyl_phase, k0, k_ch, axis=0)
            lp_k = lperm_c[s_]                                           # (k_ch, c_out)
            ll_k = lL_c[s_]                                              # (k_ch, c_out, 3)

            def _one_k(pi, lpi, lli, anti_i, Ui, psi, phi):
                # Fused gather of (parent, orbit slot, cylinder G) -> (c_out, n_cs, s, n_lr, s).
                d = D[pi, :, :, lpi[:, None], :, psi[None, :]]
                d = jnp.transpose(d, (2, 3, 0, 4, 1))                    # (s, n_lr, c_out, s, n_cs)
                wl = jnp.exp(2j * jnp.pi * (lli.astype(jnp.float64) @ kvecs[pi]))
                d = d * (wl[None, None, :, None, None] * phi[None, None, None, None, :])
                d = jnp.where(anti_i, jnp.conj(d), d)
                d = _spin_sandwich(Ui, d)
                return d.reshape(ns, n_lr * c_out, ns, n_col, n_s)

            return jax.vmap(_one_k)(p, lp_k, ll_k, anti_k, U_k, ps_k, ph_k)

        def owner_rows(lperm, lL):
            """Z rows of ``c_out`` owned slots from the whole-orbit D."""
            if hoist_cyl:
                if n_kch == 1:
                    cy_all = unfold_chunk(lperm, lL, jnp.int32(0))
                else:
                    cy_zero = jnp.zeros((nk, ns, n_lr * c_out, ns, n_col, n_s), jnp.complex128)

                    def _fill_cy(cy_acc, k0):
                        return jax.lax.dynamic_update_slice_in_dim(
                            cy_acc, unfold_chunk(lperm, lL, k0), k0, axis=0), None

                    cy_all, _ = jax.lax.scan(_fill_cy, cy_zero, jnp.asarray(k0s), unroll=1)

            def block(acc, bi):
                if hoist_cyl:
                    Fa = _axial_forward(cy_all, bi)
                elif n_kch == 1:
                    cy = unfold_chunk(lperm, lL, jnp.int32(0))
                    Fa = _axial_forward(cy, bi)
                else:
                    fa_zero = jnp.zeros((nk, n_pb, ns, n_lr * c_out, ns, n_col), jnp.complex128)

                    def _cyl_chunk(fa_acc, k0):
                        cy = unfold_chunk(lperm, lL, k0)
                        fa_c = _axial_forward(cy, bi)
                        return jax.lax.dynamic_update_slice_in_dim(fa_acc, fa_c, k0, axis=0), None

                    Fa, _ = jax.lax.scan(_cyl_chunk, fa_zero, jnp.asarray(k0s), unroll=1)
                if stop_at == 'planes':
                    return tuple(a + jnp.sum(jnp.abs(Fa)) for a in acc), None

                def group(acc, gi):
                    a_start = (bi * n_gb + gi) * n_pg
                    a0 = a_start + jnp.arange(n_pg)
                    on = (a0 < n_a).astype(jnp.float64)
                    # The group's planes of the cylinder, read in place, to the 2D
                    # transform Σ_G e^{-iG·r} of the zero-filled plane.
                    d = plane_fft(Fa, gi * n_pg, n_pg)
                    bl = jnp.exp(-2j * jnp.pi * (
                        kch[:, axis][:, None, None] * a0[None, :, None] / n_a
                        + kch[:, b_ax][:, None, None] * ib[None, None, :] / n_b
                        + kch[:, c_ax][:, None, None] * ic[None, None, :] / n_c)) / np.sqrt(N)
                    # The axis transform onto the ζ cylinder: one matmul over the
                    # group's planes, e^{-2πi (q_a + G_a) a/n_a}.
                    E = jnp.exp(-2j * jnp.pi * (jnp.asarray(qv[:, axis])[:, None, None]
                                                + za.astype(jnp.float64)[None, None, :])
                                * a0[None, :, None] / n_a) * on[None, :, None]   # (Q, n_pg, n_za)
                    d = d.reshape(nk, n_pg, ns, n_lr * c_out, ns, ps)
                    d_kfn = (jnp.concatenate((d, d), axis=3)
                             if (equal_windows and not kplane_equal_windows) else d)
                    out = []
                    zp = {}
                    for pb, kfn in batch_kernels:
                        # Mode 6 applies Bloch phase, L|R split, multi-vertex (<=4), exact
                        # conjugation-closure 2*Re(accum), and q_sel IBZ pruning in one pass!
                        Zb = kfn(d_kfn, bl)
                        if len(pb) == 1:
                            items = [(pb[0], Zb)]
                        else:
                            items = [(ij, Zb[idx_v]) for idx_v, ij in enumerate(pb)]
                        for ij, Zij in items:
                            if stop_at != 'kconv' and q_neg is not None and not in_kernel_close:
                                Zij = Zij + jnp.conj(jnp.take(Zij, jnp.asarray(q_neg), axis=0))
                            zp[ij] = Zij
                    for terms, acc_v in zip(vertex_terms, acc):
                        if len(terms) == 1 and terms[0][0] == 1.0:
                            Z = zp[terms[0][1:]]
                        else:
                            Z = sum(w * zp[(i, j)] for w, i, j in terms)
                        if stop_at == 'kconv':
                            out.append(acc_v + jnp.sum(jnp.abs(Z)))
                            continue
                        if in_kernel_qsel is None:
                            Z = jnp.take(Z, jnp.asarray(q_sel), axis=0)
                        Z = Z.reshape(Q, c_out, n_pg, n_b, n_c)
                        # Fused pre_kvecs Bloch phase + bounding-box-pruned 2D FFT!
                        Fz = adj_plane_fft(Z, pre_kvecs=q_bc, pre_phase_sign=-1).reshape(
                            Q, c_out, n_pg, adj_flat_dim)
                        Fz_zc = jnp.take(Fz, zc_idx, axis=-1)                         # (Q, c_out, n_pg, n_zc)
                        out.append(acc_v + jnp.einsum('qcpj,qpg->qcjg', Fz_zc, E))
                    return tuple(out), None

                acc, _ = jax.lax.scan(group, acc, jnp.arange(n_gb, dtype=jnp.int32), unroll=1)
                return acc, None

            init_acc = (jnp.zeros((Q, c_out, n_zc, n_za), jnp.complex128),) * n_v
            if n_blk == 1:
                acc, _ = block(init_acc, jnp.int32(0))
            else:
                acc, _ = jax.lax.scan(
                    block, init_acc, jnp.arange(n_blk, dtype=jnp.int32), unroll=1)
            if stop_at in ('planes', 'kconv'):
                return tuple(jnp.zeros((Q, c_out, n_g), jnp.complex128) + jnp.sum(jnp.abs(a))
                             for a in acc)
            return tuple(jnp.take_along_axis(a.reshape(Q, c_out, n_zc * n_za),
                                             zflat[:, None, :], axis=-1) for a in acc)

        if n_ch == 1:
            return owner_rows(lperm, lL)
        # Chunks of c_out rows; the last chunk's pad rows repeat slot 0 and are cut.
        pad = n_ch * c_out - c
        lp = jnp.pad(lperm, ((0, 0), (0, pad))).reshape(-1, n_ch, c_out).swapaxes(0, 1)
        ll = jnp.pad(lL, ((0, 0), (0, pad), (0, 0))).reshape(-1, n_ch, c_out, 3).swapaxes(0, 1)
        _, rows = jax.lax.scan(lambda _, t: (None, owner_rows(*t)), None, (lp, ll), unroll=1)
        return tuple(r.swapaxes(0, 1).reshape(Q, n_ch * c_out, n_g)[:, :c] for r in rows)

    return _planes_local


def make_route_g_planes_kernel(
    *, mesh: Mesh, kgrid, fft_grid, ns: int, b: int,
    q_sel, q_axis, q_neg, qvec_frac, n_col: int, n_s: int,
    plane_from_col, n_pg: int, axis: int, n_src: int, vertices=(0,),
    c_out: int | None = None, n_blk: int = 1, k_chunk: int | None = None,
    vertex_terms=None, equal_windows: bool = False,
    zc_static=None, stop_at: str | None = None,
):
    """Compiled Stages 1-4 kernel taking owner-sharded ``D`` (with ``donate_argnums=(0,)``).

    Used by :class:`RouteGHostPipeline` so Stage 0 can run asynchronously with
    double-buffered H2D while Stages 1-4 execute as one fused XLA program that
    donates and releases ``D`` immediately.
    """
    spec = _prepare_route_g_planes_spec(
        mesh=mesh, kgrid=kgrid, fft_grid=fft_grid, ns=ns, b=b,
        q_sel=q_sel, q_axis=q_axis, q_neg=q_neg, qvec_frac=qvec_frac,
        n_col=n_col, n_s=n_s, plane_from_col=plane_from_col, n_pg=n_pg,
        axis=axis, n_src=n_src, vertices=vertices, c_out=c_out, n_blk=n_blk,
        k_chunk=k_chunk, vertex_terms=vertex_terms, equal_windows=equal_windows,
        zc_static=zc_static, stop_at=stop_at,
    )
    key = ('route_g_planes', *spec['spec_key'])
    hit = _kernel_cache.get(key)
    if hit is not None:
        return hit

    planes_local = _build_route_g_planes_local(spec)
    n_v = spec['n_v']
    R_ = P(_XY)

    @partial(shard_map, mesh=mesh,
             in_specs=(P(None, None, _XY, None, None), P(), P(), P(), P(), (R_, R_)),
             out_specs=(P(None, _XY, None),) * n_v,
             check_vma=False)
    def _local(D, kvecs, cyl, zt, unf, lt):
        return planes_local(D, kvecs, cyl, zt, unf, lt)

    fn = jax.jit(_local, donate_argnums=(0,))
    _kernel_cache[key] = fn
    return fn


def route_g_host_stage0_peak_bytes(
    *, n_src: int, n_pc: int, ns: int, b: int, c: int, ngk_l: int,
    P: int, nb_c_max: int, equal_windows: bool, rows_bytes: int,
    fft_box_vol: int = 0,
) -> int:
    """Exact per-rank Stage-0 peak HBM bytes for :class:`RouteGHostPipeline` AOT pricing."""
    n_lr = 1 if equal_windows else 2
    d_own = 16 * int(n_src) * int(ns) * (n_lr * int(c)) * int(ns) * (int(P) * int(ngk_l) + 1)
    d_loc = n_lr * 16 * int(n_pc) * int(ns) * int(b) * int(ns) * int(ngk_l)
    psi_c = 16 * int(n_pc) * int(nb_c_max) * int(ns) * int(ngk_l)
    xb_b = 16 * int(n_pc) * int(nb_c_max) * int(ns) * int(b)
    fft_box = 0
    if int(fft_box_vol) > 0:
        box_v = int(fft_box_vol)
        ws_tile = max(
            1,
            min(
                int(nb_c_max) * int(ns),
                _STAGE0_FFT_BOX_TILE_BYTES // max(1, 16 * int(n_pc) * box_v),
            ),
        )
        fft_box = 2 * 16 * int(n_pc) * ws_tile * box_v
    in_flight = max(3 * xb_b + 3 * psi_c + fft_box + d_loc, 2 * d_loc)
    return int(rows_bytes) + (d_own if int(n_pc) < int(n_src) else 0) + in_flight


_STAGE0_FFT_BOX_TILE_BYTES = 128 * 2**20


def _eval_xb_via_sphere_fft(
    psi_c: jax.Array,
    g3_p: jax.Array,
    kvecs_p: jax.Array,
    xmu: jax.Array,
    live: jax.Array,
    *,
    fft_grid: tuple[int, int, int],
    mesh: Mesh,
    on_grid: bool = False,
) -> jax.Array:
    """Evaluate ``X_B = psi_{kns}(r_mu) * live`` from G-sharded ``psi_c = conj(psi_G)``.

    Routes strictly through :class:`common.sphere_fft.SphereBoxPlan` (pruned/full 3D IFFT
    on-grid, Barnett ES Type-2 NUFFT off-grid) — zero direct-DFT phase GEMMs and zero
    ``O(n_G * b)`` phase matrices.  Tiles ``(width, ns)`` whenever the 3D FFT box would
    exceed 128 MiB per rank.
    """
    from common.sphere_fft import SphereBoxPlan, _apply_bloch_phase_frac_points

    grid = tuple(int(v) for v in fft_grid)
    nx, ny, nz = grid
    plan = SphereBoxPlan.full(grid)
    psi_val = jnp.conj(psi_c)  # (n_pc, width, ns, ngk_l)
    n_pc, width, ns, ngk_l = (int(v) for v in psi_val.shape)
    b_dim = int(xmu.shape[0])

    if on_grid:
        box_vol = nx * ny * nz
        grid_f = jnp.asarray(grid, dtype=jnp.float64)
        grid_i = jnp.asarray(grid, dtype=jnp.int32)
        r_idx = jnp.mod(jnp.rint(xmu * grid_f[None, :]).astype(jnp.int32), grid_i[None, :])
    else:
        from centroid import es_nufft
        ov_grid = es_nufft.oversampled_grid(plan.mode_bounds, w=8, sigma=2.0)
        box_vol = int(np.prod(ov_grid))
        r_idx = None

    def _scatter_k(p_k, g_k):
        # p_k: (*lead, ngk_l), g_k: (ngk_l, 3). All non-DC G vectors are unique per rank;
        # pad slots share (0, 0, 0) with psi_val == 0, so sum DC slots separately to
        # guarantee zero-sentinel gather never clobbers G = (0, 0, 0).
        gx, gy, gz = g_k[:, 0], g_k[:, 1], g_k[:, 2]
        is_dc = ((gx % nx) == 0) & ((gy % ny) == 0) & ((gz % nz) == 0)
        dc_mask = is_dc.reshape((1,) * (p_k.ndim - 1) + (ngk_l,))
        dc_sum = jnp.sum(jnp.where(dc_mask, p_k, jnp.zeros((), dtype=p_k.dtype)), axis=-1)
        box = plan.scatter_gvecs(p_k, gx, gy, gz, mask=~is_dc)
        return box.at[..., 0, 0, 0].set(dc_sum)

    def _eval_block(p_blk):
        cbox = jax.vmap(_scatter_k, in_axes=(0, 0))(p_blk, g3_p)
        if on_grid:
            vals = plan.to_points(cbox, r_mu=r_idx, lattice=grid, norm="ortho", mesh=mesh)
            return _apply_bloch_phase_frac_points(vals, kvecs_p, xmu, sign=1)
        return plan.to_points(cbox, u_frac=xmu, norm="ortho", mesh=mesh, kvecs_frac=kvecs_p)

    n_ws = width * ns
    ws_tile = max(1, min(n_ws, _STAGE0_FFT_BOX_TILE_BYTES // max(1, 16 * n_pc * box_vol)))
    if ws_tile >= n_ws:
        X_c = _eval_block(psi_val)
    else:
        n_tiles = (n_ws + ws_tile - 1) // ws_tile
        n_pad = n_tiles * ws_tile
        p_flat = psi_val.reshape(n_pc, n_ws, ngk_l)
        if n_pad > n_ws:
            p_flat = jnp.pad(p_flat, ((0, 0), (0, n_pad - n_ws), (0, 0)))
        p_tiles = p_flat.reshape(n_pc, n_tiles, ws_tile, ngk_l)
        p_tiles = jnp.moveaxis(p_tiles, 1, 0)  # (n_tiles, n_pc, ws_tile, ngk_l)
        x_tiles = jax.lax.map(_eval_block, p_tiles)  # (n_tiles, n_pc, ws_tile, b)
        X_c = jnp.moveaxis(x_tiles, 0, 1).reshape(n_pc, n_pad, b_dim)[:, :n_ws, :].reshape(
            n_pc, width, ns, b_dim)

    return ordered_psum(X_c, _XY) * live[None, None, None, :]


def _gather_xb_p_from_face(
    psi_face: jax.Array,
    slots: jax.Array,
    live: jax.Array,
    p0: jax.Array,
    *,
    n_pc: int,
    ns: int,
    py: int,
    zero_small_spinors: bool = False,
) -> jax.Array:
    """Gather the ``b`` batch centroid slots for ``n_pc`` parents from ``psi_nmu_parent``.

    ``psi_face`` is local shard of ``P(None, 'x', None, 'y')`` with shape
    ``(n_src, nb_loc_face, ns_face, mu_loc)``.  Returns ``xb_p_x`` with shape
    ``(n_pc, nb_loc_face, ns, b)`` at ``P(None, 'x', None, None)`` using ONE
    ``psum('y')`` across only ``sqrt(P)`` ranks (zero collectives at ``P = 1``).
    """
    mu_loc = int(psi_face.shape[3])
    lo_y = jax.lax.axis_index('y') * jnp.int32(mu_loc)
    in_y = (slots >= lo_y) & (slots < lo_y + jnp.int32(mu_loc)) & (live > 0.0)
    local_mu = jnp.where(in_y, slots - lo_y, jnp.int32(0))
    psi_p = jax.lax.dynamic_slice_in_dim(psi_face, p0, n_pc, axis=0)
    if ns < int(psi_p.shape[2]):
        psi_p = psi_p[:, :, :ns, :]
    if zero_small_spinors and int(psi_p.shape[2]) == 4:
        psi_p = psi_p.at[:, :, 2:, :].set(0.0)
    gathered_y = jnp.take(psi_p, local_mu, axis=3)
    w_y = jnp.where(in_y, live, jnp.zeros((), dtype=live.dtype)).astype(gathered_y.real.dtype)
    gathered_y = gathered_y * w_y[None, None, None, :]
    return gathered_y if py == 1 else jax.lax.psum(gathered_y, 'y')  # exact-reduce: disjoint one-hot centroid shard select along 'y'


def _slice_xb_band_chunk_from_face(
    xb_p_x: jax.Array,
    b0: jax.Array,
    width: int,
    *,
    px: int,
    band_offset: int = 0,
) -> jax.Array:
    """Slice bands ``[b0, b0 + width)`` from ``xb_p_x`` (``P(None, 'x', None, None)``) -> replicated ``xb``."""
    nb_loc_f = int(xb_p_x.shape[1])
    lo_x = jax.lax.axis_index('x') * jnp.int32(nb_loc_f)
    b_glob = b0 + jnp.int32(band_offset) + jnp.arange(width, dtype=jnp.int32)
    in_x = (b_glob >= lo_x) & (b_glob < lo_x + jnp.int32(nb_loc_f))
    local_b = jnp.where(in_x, b_glob - lo_x, jnp.int32(0))
    xb_part = jnp.take(xb_p_x, local_b, axis=1)
    xb_part = jnp.where(
        in_x[None, :, None, None], xb_part, jnp.zeros((), dtype=xb_part.dtype))
    return xb_part if px == 1 else jax.lax.psum(xb_part, 'x')  # exact-reduce: disjoint one-hot band shard select along 'x'


def _gather_xb_chunk_from_face(
    psi_face: jax.Array,
    slots: jax.Array,
    live: jax.Array,
    p0: jax.Array,
    b0: jax.Array,
    width: int,
    *,
    n_pc: int,
    ns: int,
    px: int,
    py: int,
    zero_small_spinors: bool = False,
    band_offset: int | jax.Array = 0,
    face_layout: str = "nmu",
) -> jax.Array:
    """Band-chunked O(width) gather of ``xb (n_pc, width, ns, b)`` from resident face.

    Supports both finished ``PSI_NMU_SPEC = P(None, 'x', None, 'y')``
    (``face_layout='nmu'``) and live Tier-3 streaming accumulators
    ``PSI_NMU_ACC_SPEC = P(None, None, None, ('y', 'x'))``
    (``face_layout='acc_yx'``), avoiding all Stage-0 3D FFTs / ES-NUFFTs while
    maintaining strict ``O(width)`` HBM.
    """
    psi_p = jax.lax.dynamic_slice_in_dim(psi_face, p0, n_pc, axis=0)
    if ns < int(psi_p.shape[2]):
        psi_p = psi_p[:, :, :ns, :]
    if zero_small_spinors and int(psi_p.shape[2]) == 4:
        psi_p = psi_p.at[:, :, 2:, :].set(0.0)
    if face_layout == "acc_yx":
        nb_face = int(psi_face.shape[1])
        mu_loc = int(psi_face.shape[3])
        b_glob = b0 + jnp.int32(band_offset) + jnp.arange(width, dtype=jnp.int32)
        in_b = (b_glob >= jnp.int32(0)) & (b_glob < jnp.int32(nb_face))
        local_b = jnp.where(in_b, b_glob, jnp.int32(0))
        lo_mu = (
            jax.lax.axis_index('y') * jnp.int32(px) + jax.lax.axis_index('x')
        ) * jnp.int32(mu_loc)
        in_mu = (slots >= lo_mu) & (slots < lo_mu + jnp.int32(mu_loc)) & (live > 0.0)
        local_mu = jnp.where(in_mu, slots - lo_mu, jnp.int32(0))
        gathered = jnp.transpose(
            psi_p[:, local_b[:, None], :, local_mu[None, :]],
            (2, 0, 3, 1),
        )
        w_mu = jnp.where(in_mu, live, jnp.zeros((), dtype=live.dtype)).astype(gathered.real.dtype)
        gathered = jnp.where(
            in_b[None, :, None, None],
            gathered * w_mu[None, None, None, :],
            jnp.zeros((), dtype=gathered.dtype),
        )
        if px * py > 1:
            gathered = jax.lax.psum(gathered, _XY)  # exact-reduce: disjoint one-hot centroid shard select along ('x','y')
        return gathered
    if face_layout != "nmu":
        raise ValueError(f"_gather_xb_chunk_from_face: unknown face_layout={face_layout!r}")
    nb_loc_f = int(psi_face.shape[1])
    mu_loc = int(psi_face.shape[3])
    lo_x = jax.lax.axis_index('x') * jnp.int32(nb_loc_f)
    b_glob = b0 + jnp.int32(band_offset) + jnp.arange(width, dtype=jnp.int32)
    in_x = (b_glob >= lo_x) & (b_glob < lo_x + jnp.int32(nb_loc_f))
    local_b = jnp.where(in_x, b_glob - lo_x, jnp.int32(0))
    lo_y = jax.lax.axis_index('y') * jnp.int32(mu_loc)
    in_y = (slots >= lo_y) & (slots < lo_y + jnp.int32(mu_loc)) & (live > 0.0)
    local_mu = jnp.where(in_y, slots - lo_y, jnp.int32(0))
    # Fused 2-axis gather directly into (width, b, n_pc, ns) -> transpose to (n_pc, width, ns, b)
    # so neither (n_pc, width, ns, mu_loc) nor (n_pc, nb_loc_f, ns, b) is materialized.
    gathered = jnp.transpose(
        psi_p[:, local_b[:, None], :, local_mu[None, :]],
        (2, 0, 3, 1),
    )
    w_y = jnp.where(in_y, live, jnp.zeros((), dtype=live.dtype)).astype(gathered.real.dtype)
    gathered = jnp.where(
        in_x[None, :, None, None],
        gathered * w_y[None, None, None, :],
        jnp.zeros((), dtype=gathered.dtype),
    )
    if py > 1:
        gathered = jax.lax.psum(gathered, 'y')  # exact-reduce: disjoint one-hot centroid shard select along 'y'
    if px > 1:
        gathered = jax.lax.psum(gathered, 'x')  # exact-reduce: disjoint one-hot band shard select along 'x'
    return gathered


def _route_g_stage0_face_xb_kernel(
    mesh: Mesh, n_pc: int, ns: int, *, zero_small_spinors: bool = False,
):
    """Cached Stage-0 ``xb_p_x (n_pc, nb_face, ns, b)`` gather from resident ``psi_nmu_parent``."""
    key = ('route_g_s0_face_xb', _mesh_id(mesh), int(n_pc), int(ns), bool(zero_small_spinors))
    hit = _kernel_cache.get(key)
    if hit is not None:
        return hit
    n_pc_i = int(n_pc)
    ns_i = int(ns)
    py_i = int(mesh.shape['y'])
    z_small = bool(zero_small_spinors)

    @partial(shard_map, mesh=mesh,
             in_specs=(P(None, 'x', None, 'y'), P(), P(), P()),
             out_specs=P(None, 'x', None, None), check_vma=False)
    def _gather(psi_face, slots, live, p0):
        return _gather_xb_p_from_face(
            psi_face, slots, live, p0, n_pc=n_pc_i, ns=ns_i, py=py_i,
            zero_small_spinors=z_small)

    fn = jax.jit(_gather)
    _kernel_cache[key] = fn
    return fn


def _route_g_stage0_step_kernel(
    mesh: Mesh,
    fft_grid: tuple[int, int, int],
    width: int,
    *,
    both: bool,
    use_psi_face: bool = False,
    on_grid: bool = False,
    band_offset: int = 0,
    face_direct: bool = False,
    n_pc: int | None = None,
    ns: int | None = None,
    zero_small_spinors: bool = False,
    face_layout: str = "nmu",
    dynamic_band_offset: bool = False,
    allow_stage0_fft_fallback: bool = False,
):
    """Cached donated Stage-0 band-chunk update (reuses ``psi_nmu_parent`` / live ``accs_y`` or SphereBoxPlan)."""
    from isdf.pair_kernels import pair_projectors_lr
    grid_i = tuple(int(v) for v in fft_grid)
    if (not use_psi_face) and (not allow_stage0_fft_fallback) and int(np.prod(grid_i)) >= 32**3:
        raise RuntimeError(
            f"GATE route_g_stage0_fft_fallback: got use_psi_face=False on production "
            f"FFT grid {grid_i} (N={int(np.prod(grid_i)):,}); want live "
            "psi_nmu_parent/accs_y face reuse (use_psi_face=True); why Stage-0 3D FFT/"
            "ES-NUFFT recomputes O(nb * n_batch) transforms; fix pass use_psi_face=True "
            "(or allow_stage0_fft_fallback=True for explicit diagnostics)."
        )
    face_direct_b = bool(use_psi_face and face_direct)
    n_pc_i = None if (not face_direct_b or n_pc is None) else int(n_pc)
    ns_i = None if (not face_direct_b or ns is None) else int(ns)
    z_small_b = bool(face_direct_b and zero_small_spinors)
    face_layout_s = str(face_layout) if face_direct_b else "nmu"
    if face_layout_s not in ("nmu", "acc_yx"):
        raise ValueError(f"_route_g_stage0_step_kernel: unknown face_layout={face_layout!r}")
    dyn_off_b = bool(face_direct_b and dynamic_band_offset)
    b_off_key = 0 if dyn_off_b else int(band_offset)
    key = ('route_g_s0_step', _mesh_id(mesh), grid_i, int(width), bool(both),
           bool(use_psi_face), bool(on_grid), b_off_key,
           face_direct_b, n_pc_i, ns_i, z_small_b, face_layout_s, dyn_off_b)
    hit = _kernel_cache.get(key)
    if hit is not None:
        return hit
    w_i = int(width)
    px_i = int(mesh.shape['x'])
    py_i = int(mesh.shape['y'])
    b_off_i = int(band_offset)
    D_LOC = P(None, None, None, None, _XY)
    G_ = P(None, None, None, _XY)
    XB_X = P(None, 'x', None, None)
    FACE_ = P(None, None, None, ('y', 'x')) if face_layout_s == "acc_yx" else P(None, 'x', None, 'y')
    G3_ = P(None, _XY, None)

    if face_direct_b:
        if n_pc_i is None or ns_i is None:
            raise ValueError("_route_g_stage0_step_kernel(face_direct=True) requires n_pc and ns")
        if dyn_off_b:
            if both:
                @partial(shard_map, mesh=mesh,
                         in_specs=((D_LOC, D_LOC), G_, FACE_, P(), P(), P(), P(), P(), P(), P(), P(), P()),
                         out_specs=((D_LOC, D_LOC), P()), check_vma=False)
                def _step(acc, psi_c, psi_face, slots, live, p0, w_l, w_r, b0, off, hi, face_b0):
                    b_idx = jnp.arange(w_i, dtype=jnp.int32)
                    mask = ((b_idx >= off) & (b_idx < hi)).astype(w_l.dtype)
                    wl_c = jax.lax.dynamic_slice_in_dim(w_l, b0, w_i, axis=0) * mask
                    wr_c = jax.lax.dynamic_slice_in_dim(w_r, b0, w_i, axis=0) * mask
                    xb = _gather_xb_chunk_from_face(
                        psi_face, slots, live, p0, b0, w_i,
                        n_pc=n_pc_i, ns=ns_i, px=px_i, py=py_i,
                        zero_small_spinors=z_small_b, band_offset=face_b0,
                        face_layout=face_layout_s)
                    dl_c, dr_c = pair_projectors_lr(xb, psi_c, wl_c, wr_c)
                    dl_new = acc[0] + dl_c
                    dr_new = acc[1] + dr_c
                    return (dl_new, dr_new), jnp.real(dl_new.reshape(-1)[0])
            else:
                @partial(shard_map, mesh=mesh,
                         in_specs=(D_LOC, G_, FACE_, P(), P(), P(), P(), P(), P(), P(), P()),
                         out_specs=(D_LOC, P()), check_vma=False)
                def _step(acc, psi_c, psi_face, slots, live, p0, w_a, b0, off, hi, face_b0):
                    b_idx = jnp.arange(w_i, dtype=jnp.int32)
                    mask = ((b_idx >= off) & (b_idx < hi)).astype(w_a.dtype)
                    wa_c = jax.lax.dynamic_slice_in_dim(w_a, b0, w_i, axis=0) * mask
                    xb = _gather_xb_chunk_from_face(
                        psi_face, slots, live, p0, b0, w_i,
                        n_pc=n_pc_i, ns=ns_i, px=px_i, py=py_i,
                        zero_small_spinors=z_small_b, band_offset=face_b0,
                        face_layout=face_layout_s)
                    x_t = jnp.transpose(xb, (0, 2, 3, 1))
                    d_c = jnp.einsum('kamn,kndr->kamdr', x_t * wa_c, psi_c)
                    d_new = acc + d_c
                    return d_new, jnp.real(d_new.reshape(-1)[0])
        elif both:
            @partial(shard_map, mesh=mesh,
                     in_specs=((D_LOC, D_LOC), G_, FACE_, P(), P(), P(), P(), P(), P(), P(), P()),
                     out_specs=((D_LOC, D_LOC), P()), check_vma=False)
            def _step(acc, psi_c, psi_face, slots, live, p0, w_l, w_r, b0, off, hi):
                b_idx = jnp.arange(w_i, dtype=jnp.int32)
                mask = ((b_idx >= off) & (b_idx < hi)).astype(w_l.dtype)
                wl_c = jax.lax.dynamic_slice_in_dim(w_l, b0, w_i, axis=0) * mask
                wr_c = jax.lax.dynamic_slice_in_dim(w_r, b0, w_i, axis=0) * mask
                xb = _gather_xb_chunk_from_face(
                    psi_face, slots, live, p0, b0, w_i,
                    n_pc=n_pc_i, ns=ns_i, px=px_i, py=py_i,
                    zero_small_spinors=z_small_b, band_offset=b_off_i,
                    face_layout=face_layout_s)
                dl_c, dr_c = pair_projectors_lr(xb, psi_c, wl_c, wr_c)
                dl_new = acc[0] + dl_c
                dr_new = acc[1] + dr_c
                return (dl_new, dr_new), jnp.real(dl_new.reshape(-1)[0])
        else:
            @partial(shard_map, mesh=mesh,
                     in_specs=(D_LOC, G_, FACE_, P(), P(), P(), P(), P(), P(), P()),
                     out_specs=(D_LOC, P()), check_vma=False)
            def _step(acc, psi_c, psi_face, slots, live, p0, w_a, b0, off, hi):
                b_idx = jnp.arange(w_i, dtype=jnp.int32)
                mask = ((b_idx >= off) & (b_idx < hi)).astype(w_a.dtype)
                wa_c = jax.lax.dynamic_slice_in_dim(w_a, b0, w_i, axis=0) * mask
                xb = _gather_xb_chunk_from_face(
                    psi_face, slots, live, p0, b0, w_i,
                    n_pc=n_pc_i, ns=ns_i, px=px_i, py=py_i,
                    zero_small_spinors=z_small_b, band_offset=b_off_i,
                    face_layout=face_layout_s)
                x_t = jnp.transpose(xb, (0, 2, 3, 1))
                d_c = jnp.einsum('kamn,kndr->kamdr', x_t * wa_c, psi_c)
                d_new = acc + d_c
                return d_new, jnp.real(d_new.reshape(-1)[0])
    elif use_psi_face:
        if both:
            @partial(shard_map, mesh=mesh,
                     in_specs=((D_LOC, D_LOC), G_, XB_X, P(), P(), P(), P(), P()),
                     out_specs=((D_LOC, D_LOC), P()), check_vma=False)
            def _step(acc, psi_c, xb_p_x, w_l, w_r, b0, off, hi):
                b_idx = jnp.arange(w_i, dtype=jnp.int32)
                mask = ((b_idx >= off) & (b_idx < hi)).astype(w_l.dtype)
                wl_c = jax.lax.dynamic_slice_in_dim(w_l, b0, w_i, axis=0) * mask
                wr_c = jax.lax.dynamic_slice_in_dim(w_r, b0, w_i, axis=0) * mask
                xb = _slice_xb_band_chunk_from_face(xb_p_x, b0, w_i, px=px_i, band_offset=b_off_i)
                dl_c, dr_c = pair_projectors_lr(xb, psi_c, wl_c, wr_c)
                dl_new = acc[0] + dl_c
                dr_new = acc[1] + dr_c
                return (dl_new, dr_new), jnp.real(dl_new.reshape(-1)[0])
        else:
            @partial(shard_map, mesh=mesh,
                     in_specs=(D_LOC, G_, XB_X, P(), P(), P(), P()),
                     out_specs=(D_LOC, P()), check_vma=False)
            def _step(acc, psi_c, xb_p_x, w_a, b0, off, hi):
                b_idx = jnp.arange(w_i, dtype=jnp.int32)
                mask = ((b_idx >= off) & (b_idx < hi)).astype(w_a.dtype)
                wa_c = jax.lax.dynamic_slice_in_dim(w_a, b0, w_i, axis=0) * mask
                xb = _slice_xb_band_chunk_from_face(xb_p_x, b0, w_i, px=px_i, band_offset=b_off_i)
                x_t = jnp.transpose(xb, (0, 2, 3, 1))
                d_c = jnp.einsum('kamn,kndr->kamdr', x_t * wa_c, psi_c)
                d_new = acc + d_c
                return d_new, jnp.real(d_new.reshape(-1)[0])
    else:
        if both:
            @partial(shard_map, mesh=mesh,
                     in_specs=((D_LOC, D_LOC), G_, P(), G3_, P(), P(), P(), P(), P(), P(), P(), P()),
                     out_specs=((D_LOC, D_LOC), P()), check_vma=False)
            def _step(acc, psi_c, kvecs, g3, xmu, live, p0, w_l, w_r, b0, off, hi):
                n_pc_loc = int(psi_c.shape[0])
                b_idx = jnp.arange(w_i, dtype=jnp.int32)
                mask = ((b_idx >= off) & (b_idx < hi)).astype(w_l.dtype)
                wl_c = jax.lax.dynamic_slice_in_dim(w_l, b0, w_i, axis=0) * mask
                wr_c = jax.lax.dynamic_slice_in_dim(w_r, b0, w_i, axis=0) * mask
                kvecs_p = jax.lax.dynamic_slice_in_dim(kvecs, p0, n_pc_loc, axis=0)
                g3_p = jax.lax.dynamic_slice_in_dim(g3, p0, n_pc_loc, axis=0)
                xb = _eval_xb_via_sphere_fft(
                    psi_c, g3_p, kvecs_p, xmu, live, fft_grid=grid_i, mesh=mesh, on_grid=on_grid)
                dl_c, dr_c = pair_projectors_lr(xb, psi_c, wl_c, wr_c)
                dl_new = acc[0] + dl_c
                dr_new = acc[1] + dr_c
                return (dl_new, dr_new), jnp.real(dl_new.reshape(-1)[0])
        else:
            @partial(shard_map, mesh=mesh,
                     in_specs=(D_LOC, G_, P(), G3_, P(), P(), P(), P(), P(), P(), P()),
                     out_specs=(D_LOC, P()), check_vma=False)
            def _step(acc, psi_c, kvecs, g3, xmu, live, p0, w_a, b0, off, hi):
                n_pc_loc = int(psi_c.shape[0])
                b_idx = jnp.arange(w_i, dtype=jnp.int32)
                mask = ((b_idx >= off) & (b_idx < hi)).astype(w_a.dtype)
                wa_c = jax.lax.dynamic_slice_in_dim(w_a, b0, w_i, axis=0) * mask
                kvecs_p = jax.lax.dynamic_slice_in_dim(kvecs, p0, n_pc_loc, axis=0)
                g3_p = jax.lax.dynamic_slice_in_dim(g3, p0, n_pc_loc, axis=0)
                xb = _eval_xb_via_sphere_fft(
                    psi_c, g3_p, kvecs_p, xmu, live, fft_grid=grid_i, mesh=mesh, on_grid=on_grid)
                x_t = jnp.transpose(xb, (0, 2, 3, 1))
                d_c = jnp.einsum('kamn,kndr->kamdr', x_t * wa_c, psi_c)
                d_new = acc + d_c
                return d_new, jnp.real(d_new.reshape(-1)[0])

    fn = jax.jit(_step, donate_argnums=(0,))
    _kernel_cache[key] = fn
    return fn


def _route_g_stage0_scatter_kernel(
    mesh: Mesh, n_pc: int, ns: int, c: int, *, equal_windows: bool, single_chunk: bool,
):
    """Cached Stage-0 all-to-all scatter from G-sharded ``D_l[, D_r]`` into owner-sharded ``D``."""
    key = ('route_g_s0_scatter', _mesh_id(mesh), int(n_pc), int(ns), int(c),
           bool(equal_windows), bool(single_chunk))
    hit = _kernel_cache.get(key)
    if hit is not None:
        return hit
    P_ = _mesh_size(mesh)
    n_pc_i, ns_i, c_i = int(n_pc), int(ns), int(c)
    D_LOC = P(None, None, None, None, _XY)
    D_OWN = P(None, None, _XY, None, None)

    if single_chunk:
        if equal_windows:
            @partial(shard_map, mesh=mesh, in_specs=(D_LOC,),
                     out_specs=D_OWN, check_vma=False)
            def _sc(d_l):
                d = d_l.reshape(n_pc_i, ns_i, P_ * c_i, ns_i, -1)
                d = lxkit.all_to_all(d, _XY, split_axis=2, concat_axis=4, tiled=True)
                return jnp.pad(d, ((0, 0), (0, 0), (0, 0), (0, 0), (0, 1)))
        else:
            @partial(shard_map, mesh=mesh, in_specs=(D_LOC, D_LOC),
                     out_specs=D_OWN, check_vma=False)
            def _sc(d_l, d_r):
                d = jnp.stack((d_l, d_r), axis=2).reshape(n_pc_i, ns_i, 2, P_, c_i, ns_i, -1)
                d = jnp.moveaxis(d, 3, 2).reshape(n_pc_i, ns_i, P_ * 2 * c_i, ns_i, -1)
                d = lxkit.all_to_all(d, _XY, split_axis=2, concat_axis=4, tiled=True)
                return jnp.pad(d, ((0, 0), (0, 0), (0, 0), (0, 0), (0, 1)))
        fn = jax.jit(_sc)
    else:
        if equal_windows:
            @partial(shard_map, mesh=mesh, in_specs=(D_OWN, D_LOC, P()),
                     out_specs=D_OWN, check_vma=False)
            def _sc(D, d_l, p0):
                d = d_l.reshape(n_pc_i, ns_i, P_ * c_i, ns_i, -1)
                d = lxkit.all_to_all(d, _XY, split_axis=2, concat_axis=4, tiled=True)
                return jax.lax.dynamic_update_slice_in_dim(D, d, p0, axis=0)
        else:
            @partial(shard_map, mesh=mesh, in_specs=(D_OWN, D_LOC, D_LOC, P()),
                     out_specs=D_OWN, check_vma=False)
            def _sc(D, d_l, d_r, p0):
                d = jnp.stack((d_l, d_r), axis=2).reshape(n_pc_i, ns_i, 2, P_, c_i, ns_i, -1)
                d = jnp.moveaxis(d, 3, 2).reshape(n_pc_i, ns_i, P_ * 2 * c_i, ns_i, -1)
                d = lxkit.all_to_all(d, _XY, split_axis=2, concat_axis=4, tiled=True)
                return jax.lax.dynamic_update_slice_in_dim(D, d, p0, axis=0)
        fn = jax.jit(_sc, donate_argnums=(0,))

    _kernel_cache[key] = fn
    return fn


def _route_g_stage0_scale_kernel(mesh: Mesh):
    """Cached non-donating ``inc * D_l`` initializer for Tier-3 ``split_lr_psi``."""
    key = ('route_g_s0_scale', _mesh_id(mesh))
    hit = _kernel_cache.get(key)
    if hit is not None:
        return hit
    D_LOC = P(None, None, None, None, _XY)

    @partial(shard_map, mesh=mesh, in_specs=(D_LOC, P()),
             out_specs=D_LOC, check_vma=False)
    def _scale(d_l, inc):
        return d_l * inc

    fn = jax.jit(_scale)
    _kernel_cache[key] = fn
    return fn


class RouteGHostPipeline(CollectiveIOGuard):
    """Double-buffered async H2D Route-G executor (replaces synchronous ``io_callback``).

    Stages host ``ψ(G)`` band chunks onto local devices via
    :func:`common.collectives.put_local_device_shards` with depth-1 double
    buffering: ``step(k)`` is enqueued BEFORE waiting on ``tok_{k-1}`` and
    staging ``chunk(k + 1)``, keeping strictly ``<= 2`` host chunks live in HBM
    with 0 GPU bubbles and full H2D/compute overlap.  Uses zero-copy contiguous
    views when ``n_pc == 1``, and a 2-slot reusable ring buffer otherwise.
    Supports ``equal_windows``, ``nb_l_split`` 2-phase, general asymmetric, and
    Tier-3 ``split_lr_psi`` (skipping Phase 2 when ``r_len == 0``), plus
    bispinor spinor slicing and ``zero_small_spinors``.
    """

    def __init__(
        self,
        *,
        mesh: Mesh,
        fft_grid,
        ns: int,
        b: int,
        n_src: int,
        n_pc: int,
        ngk_l: int,
        nb_l_tot: int,
        planes_ex,
        equal_windows: bool = False,
        nb_l_split: int | None = None,
        split_lr_psi: bool = False,
        nb_r_tot: int | None = None,
        nb_chunk: int | None = None,
        use_psi_face: bool = False,
        psi_face_shape: tuple[int, int, int, int] | None = None,
        face_layout: str = "nmu",
        on_grid: bool = False,
        zero_small_spinors: bool = False,
        band_offset: int = 0,
        room_bytes: float | int | None = None,
        allow_stage0_fft_fallback: bool = False,
    ):
        from common.collectives import device_put_process_local_cached

        self.mesh = mesh
        self.fft_grid = tuple(int(v) for v in fft_grid)
        self.P = _mesh_size(mesh)
        self.ns = int(ns)
        self.b = int(b)
        if self.b % self.P:
            raise ValueError(f"RouteGHostPipeline: batch {self.b} must divide P={self.P}")
        self.c = self.b // self.P
        self.n_src = int(n_src)
        self.n_pc = min(int(n_pc), self.n_src)
        if self.n_pc < 1:
            raise ValueError(f"RouteGHostPipeline: n_pc {self.n_pc} must be >= 1")
        self.ngk_l = int(ngk_l)
        self.ngk_g = self.P * self.ngk_l
        self.nb_l_tot = int(nb_l_tot)
        self.split_lr_psi = bool(split_lr_psi)
        self.equal_windows = bool(equal_windows)
        if self.split_lr_psi and self.equal_windows:
            raise ValueError("RouteGHostPipeline: split_lr_psi=True requires equal_windows=False")
        self.n_lr = 1 if self.equal_windows else 2
        self.nb_r_tot = int(nb_r_tot) if (self.split_lr_psi and nb_r_tot is not None) else self.nb_l_tot
        self.nb_l_split = None if nb_l_split is None else int(nb_l_split)
        self.N = int(np.prod(self.fft_grid))
        self.planes_ex = planes_ex
        self.use_psi_face = bool(use_psi_face)
        self._allow_stage0_fft_fallback = bool(allow_stage0_fft_fallback)
        if (not self.use_psi_face) and (not self._allow_stage0_fft_fallback) and self.N >= 32**3:
            raise RuntimeError(
                f"GATE route_g_stage0_fft_fallback: got use_psi_face=False on production "
                f"FFT grid {self.fft_grid} (N={self.N:,}); want live psi_nmu_parent/accs_y "
                "face reuse (use_psi_face=True); why Stage-0 3D FFT/ES-NUFFT recomputes "
                "O(nb * n_batch) transforms (19x slowdown on refined off-grid centroids); "
                "fix pass psi_face / use_psi_face=True (or allow_stage0_fft_fallback=True "
                "for explicit diagnostics)."
            )
        self.face_layout = str(face_layout)
        if self.face_layout not in ("nmu", "acc_yx"):
            raise ValueError(f"RouteGHostPipeline: unknown face_layout={face_layout!r}")
        self.psi_face_shape = (
            None if psi_face_shape is None else tuple(int(v) for v in psi_face_shape)
        )
        if self.use_psi_face and self.psi_face_shape is None:
            raise ValueError("RouteGHostPipeline(use_psi_face=True) requires psi_face_shape")
        self.on_grid = bool(on_grid)
        self.zero_small_spinors = bool(zero_small_spinors)
        self.band_offset = int(band_offset)
        if nb_chunk is None:
            self.n_pc = route_g_parent_chunk_width(
                n_src=self.n_src, n_pc=self.n_pc, ns=self.ns, b=self.b,
                ngk_l=self.ngk_l, nb_tot=max(self.nb_l_tot, self.nb_r_tot),
                psi_source='host', room_bytes=room_bytes,
            )

        self.nb_c_1, self.nb_c_2 = route_g_band_chunk_widths(
            n_pc=self.n_pc, ns=self.ns, b=self.b, ngk_l=self.ngk_l,
            nb_tot=self.nb_l_tot, nb_l_split=self.nb_l_split,
            nb_r_tot=(self.nb_r_tot if self.split_lr_psi else None),
            nb_chunk=nb_chunk, equal_windows=self.equal_windows,
            split_lr_psi=self.split_lr_psi, psi_source='host',
            room_bytes=room_bytes,
        )
        self.p0s = tuple(
            int(v) for v in np.minimum(
                np.arange(-(-self.n_src // self.n_pc)) * self.n_pc,
                self.n_src - self.n_pc,
            ).astype(np.int32)
        )
        self.single_chunk = (len(self.p0s) == 1)
        self.rep = NamedSharding(mesh, P())
        self.psi_sharding = NamedSharding(mesh, P(None, None, None, _XY))
        self._g3_sharding = NamedSharding(mesh, P(None, _XY, None))
        self._face_sharding = NamedSharding(
            mesh,
            P(None, None, None, ('y', 'x')) if self.face_layout == "acc_yx" else P(None, 'x', None, 'y'),
        )
        self._xb_x_sharding = NamedSharding(mesh, P(None, 'x', None, None))
        self._d_loc_sharding = NamedSharding(mesh, P(None, None, None, None, _XY))
        self._d_own_sharding = NamedSharding(mesh, P(None, None, _XY, None, None))

        # Local device -> (x, y) mesh coordinate table in mesh.local_devices order.
        global_coords = {
            id(dev): (int(idx[0]), int(idx[1]))
            for idx, dev in np.ndenumerate(np.asarray(mesh.devices))
        }
        self._local_dev_coords = [
            (dev, global_coords[id(dev)]) for dev in mesh.local_devices
        ]

        # Pre-cached scalar control operands & reusable 2-slot host ring buffers.
        self._i32_cache: dict[int, jax.Array] = {}
        self._p0_devs = [self._cached_i32(p0) for p0 in self.p0s]
        self._rings: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        self._step_ex_cache: dict[tuple, object] = {}
        self._executor: SerialLane | None = None
        self._active_executor: SerialLane | None = None
        self._init_io_guard(
            io_path="route_g_host_pipeline",
            io_stage_prefix="route_g",
            collective_close=False,
        )
        self.h2d_bytes: int = 0
        self.h2d_enqueue_s: float = 0.0
        self.h2d_chunks: int = 0

        # Pre-compile Stage-0 support executables from abstract shapes (0 HBM allocs).
        S = jax.ShapeDtypeStruct
        i32_abs = S((), jnp.int32, sharding=self.rep)
        d_loc_abs = S((self.n_pc, self.ns, self.b, self.ns, self.ngk_g),
                      jnp.complex128, sharding=self._d_loc_sharding)
        d_own_abs = S((self.n_src, self.ns, self.P * self.n_lr * self.c, self.ns, self.ngk_g + 1),
                      jnp.complex128, sharding=self._d_own_sharding)
        self._xb_face_ex = None
        self._zeros_d_loc_ex = _zero_program(d_loc_abs)
        self._zeros_D_ex = None if self.single_chunk else _zero_program(d_own_abs)
        sc_fn = _route_g_stage0_scatter_kernel(
            mesh, self.n_pc, self.ns, self.c,
            equal_windows=self.equal_windows, single_chunk=self.single_chunk)
        if self.single_chunk:
            sc_args = (d_loc_abs,) if self.equal_windows else (d_loc_abs, d_loc_abs)
        else:
            sc_args = ((d_own_abs, d_loc_abs, i32_abs) if self.equal_windows
                       else (d_own_abs, d_loc_abs, d_loc_abs, i32_abs))
        self._scatter_ex, _ = _compile_phase(sc_fn, *sc_args)
        self._scale_ex = None
        if self.split_lr_psi:
            f64_abs = S((), jnp.float64, sharding=self.rep)
            self._scale_ex, _ = _compile_phase(
                _route_g_stage0_scale_kernel(mesh), d_loc_abs, f64_abs)
            self._inc_one_dev = device_put_process_local_cached(np.float64(1.0), self.rep)

    def _get_executor(self) -> SerialLane:
        """Lazily create and reuse ONE shared-pool FIFO lane across mu-batches."""
        if self._executor is None:
            self._executor = SerialLane(_get_shared_io_pool)
        return self._executor

    def _cached_i32(self, val: int):
        v = int(val)
        arr = self._i32_cache.get(v)
        if arr is None:
            from common.collectives import device_put_process_local_cached
            arr = device_put_process_local_cached(np.int32(v), self.rep)
            self._i32_cache[v] = arr
        return arr

    def _get_step_ex(self, *, width: int, len_w: int, w_dtype, both: bool):
        key = (int(width), int(len_w), str(w_dtype), bool(both))
        ex = self._step_ex_cache.get(key)
        if ex is None:
            S = jax.ShapeDtypeStruct
            d_loc_abs = S((self.n_pc, self.ns, self.b, self.ns, self.ngk_g),
                          jnp.complex128, sharding=self._d_loc_sharding)
            psi_abs = S((self.n_pc, int(width), self.ns, self.ngk_g),
                        jnp.complex128, sharding=self.psi_sharding)
            w_abs = S((int(len_w),), w_dtype, sharding=self.rep)
            i32_abs = S((), jnp.int32, sharding=self.rep)
            fn = _route_g_stage0_step_kernel(
                self.mesh, self.fft_grid, int(width), both=both,
                use_psi_face=self.use_psi_face, on_grid=self.on_grid,
                band_offset=self.band_offset,
                face_direct=self.use_psi_face,
                n_pc=self.n_pc, ns=self.ns,
                zero_small_spinors=self.zero_small_spinors,
                face_layout=self.face_layout,
                dynamic_band_offset=self.use_psi_face,
                allow_stage0_fft_fallback=self._allow_stage0_fft_fallback)
            if self.use_psi_face:
                face_abs = S(self.psi_face_shape, jnp.complex128, sharding=self._face_sharding)
                slots_abs = S((self.b,), jnp.int32, sharding=self.rep)
                live_abs = S((self.b,), jnp.float64, sharding=self.rep)
                if both:
                    ex, _ = _compile_phase(
                        fn, (d_loc_abs, d_loc_abs), psi_abs, face_abs, slots_abs,
                        live_abs, i32_abs, w_abs, w_abs, i32_abs, i32_abs, i32_abs, i32_abs)
                else:
                    ex, _ = _compile_phase(
                        fn, d_loc_abs, psi_abs, face_abs, slots_abs,
                        live_abs, i32_abs, w_abs, i32_abs, i32_abs, i32_abs, i32_abs)
            else:
                kvecs_abs = S((self.n_src, 3), jnp.float64, sharding=self.rep)
                g3_abs = S((self.n_src, self.ngk_g, 3), jnp.int32, sharding=self._g3_sharding)
                xmu_abs = S((self.b, 3), jnp.float64, sharding=self.rep)
                live_abs = S((self.b,), jnp.float64, sharding=self.rep)
                if both:
                    ex, _ = _compile_phase(
                        fn, (d_loc_abs, d_loc_abs), psi_abs, kvecs_abs, g3_abs,
                        xmu_abs, live_abs, i32_abs,
                        w_abs, w_abs, i32_abs, i32_abs, i32_abs)
                else:
                    ex, _ = _compile_phase(
                        fn, d_loc_abs, psi_abs, kvecs_abs, g3_abs,
                        xmu_abs, live_abs, i32_abs,
                        w_abs, i32_abs, i32_abs, i32_abs)
            self._step_ex_cache[key] = ex
        return ex

    def _put_chunk(
        self, host_tiles: dict, *, p0: int, b0: int, width: int, slot: int,
        zero_small_spinors: bool, eff_end: int | None = None,
    ):
        """Pack one ``(n_pc, width, ns, ngk_l)`` host chunk per local device (pure NumPy, ZERO JAX)."""
        from common.collectives import _advise_hugepage
        ns_eff = self.ns
        n_pc = self.n_pc
        slot_idx = int(slot) & 1
        local_shards = []
        for dev_idx, (dev, xy) in enumerate(self._local_dev_coords):
            tile = host_tiles[xy]
            end_b = int(tile.shape[1]) if eff_end is None else min(int(eff_end), int(tile.shape[1]))
            avail = max(0, min(width, end_b - b0))
            if (n_pc == 1
                    and avail == width
                    and ns_eff == int(tile.shape[2])
                    and tile.dtype == np.complex128
                    and tile.flags.c_contiguous
                    and not (zero_small_spinors and ns_eff == 4)):
                # Zero-copy contiguous slice directly from the parent host tile.
                buf = tile[p0:p0 + 1, b0:b0 + width, :, :]
            else:
                rkey = (dev_idx, int(width))
                pair = self._rings.get(rkey)
                if pair is None:
                    sh = (n_pc, int(width), ns_eff, self.ngk_l)
                    b0_arr = np.empty(sh, dtype=np.complex128)
                    b1_arr = np.empty(sh, dtype=np.complex128)
                    _advise_hugepage(b0_arr)
                    _advise_hugepage(b1_arr)
                    pair = (b0_arr, b1_arr)
                    self._rings[rkey] = pair
                buf = pair[slot_idx]
                if avail == width:
                    buf[:, :, :, :] = tile[p0:p0 + n_pc, b0:b0 + width, :ns_eff, :]
                    if zero_small_spinors and ns_eff == 4:
                        buf[:, :, 2:, :] = 0.0
                else:
                    if avail > 0:
                        buf[:, :avail, :, :] = tile[p0:p0 + n_pc, b0:b0 + avail, :ns_eff, :]
                        if zero_small_spinors and ns_eff == 4:
                            buf[:, :avail, 2:, :] = 0.0
                    if avail < width:
                        buf[:, avail:, :, :] = 0.0
            local_shards.append((dev, buf))
        return local_shards, int(width)

    def _enqueue_device_chunk(self, packed):
        """Main-thread H2D transfer of a worker-packed ``(local_shards, width)`` chunk."""
        from common.collectives import put_local_device_shards
        local_shards, width = packed
        t_h2d0 = time.perf_counter()
        out = put_local_device_shards(
            (self.n_pc, int(width), self.ns, self.ngk_g), self.psi_sharding, local_shards)
        self.h2d_enqueue_s += time.perf_counter() - t_h2d0
        self.h2d_bytes += sum(int(buf.nbytes) for _, buf in local_shards)
        self.h2d_chunks += 1
        return out

    @staticmethod
    def _segment_steps(
        *, b_start: int, b_len: int, active_len: int | None, width: int,
    ) -> tuple[tuple[int, ...], tuple[int, ...], int]:
        """Compute deterministic ``(abs_b0s, b_offs, eff_end)`` chunk steps for one segment."""
        eff_len = int(b_len) if active_len is None else min(int(b_len), int(active_len))
        if eff_len <= 0:
            return (), (), int(b_start)
        eff_end = int(b_start) + eff_len
        if eff_len <= width:
            return (int(b_start),), (0,), eff_end
        n_bch = -(-eff_len // width)
        rel_starts = np.arange(n_bch, dtype=np.int32) * width
        rel_b0s = np.minimum(rel_starts, eff_len - width).astype(np.int32)
        b_offs = tuple(int(v) for v in (rel_starts - rel_b0s))
        abs_b0s = tuple(int(v) for v in (rel_b0s + int(b_start)))
        return abs_b0s, b_offs, eff_end

    def run_batch(
        self,
        host_tiles: dict,
        w_l,
        w_r,
        kvecs,
        g3,
        xmu,
        live,
        cyl,
        zt,
        unf,
        lt,
        *,
        host_tiles_r: dict | None = None,
        include_l_in_r: float = 0.0,
        l_len: int | None = None,
        r_len: int | None = None,
        zero_small_spinors: bool = False,
        psi_nmu_parent=None,
        slots=None,
        face_b0_l: int | None = None,
        face_b0_r: int | None = None,
    ):
        """Run Stage 0 (1-thread double-buffered async H2D) then dispatch Stages 1-4 via ``planes_ex``."""
        from common.collectives import device_put_process_local_cached

        if self.use_psi_face and (psi_nmu_parent is None or slots is None):
            raise ValueError(
                "RouteGHostPipeline(use_psi_face=True) requires psi_nmu_parent and slots")

        # Pre-plan the flat chunk sequence across every p0 and Phase-1 -> Phase-2
        # transition so the dedicated 1-thread H2D producer prefetches across
        # segment and parent-chunk boundaries with strictly <= 2 chunks (<= 256 MiB)
        # live in HBM / PJRT pinned memory at any instant.
        need_r_seg = bool(self.split_lr_psi and (r_len is None or int(r_len) > 0))
        if need_r_seg and host_tiles_r is None:
            raise ValueError("RouteGHostPipeline(split_lr_psi=True) requires host_tiles_r")

        chunk_tasks: list[tuple[dict, int, int, int, int]] = []
        p_plans: list[tuple[int, int, tuple, tuple | None]] = []
        for p_idx, p0 in enumerate(self.p0s):
            if self.split_lr_psi:
                s1_b0s, s1_offs, s1_end = self._segment_steps(
                    b_start=0, b_len=self.nb_l_tot, active_len=l_len, width=self.nb_c_1)
                lo1 = len(chunk_tasks)
                for b0 in s1_b0s:
                    chunk_tasks.append((host_tiles, p0, b0, self.nb_c_1, s1_end))
                seg1 = (lo1, s1_b0s, s1_offs, s1_end, self.nb_c_1, w_l, None, False)
                seg2 = None
                if need_r_seg:
                    s2_b0s, s2_offs, s2_end = self._segment_steps(
                        b_start=0, b_len=self.nb_r_tot, active_len=r_len, width=self.nb_c_2)
                    lo2 = len(chunk_tasks)
                    for b0 in s2_b0s:
                        chunk_tasks.append((host_tiles_r, p0, b0, self.nb_c_2, s2_end))
                    seg2 = (lo2, s2_b0s, s2_offs, s2_end, self.nb_c_2, w_r, None, False)
            elif self.equal_windows:
                s1_b0s, s1_offs, s1_end = self._segment_steps(
                    b_start=0, b_len=self.nb_l_tot, active_len=l_len, width=self.nb_c_1)
                lo1 = len(chunk_tasks)
                for b0 in s1_b0s:
                    chunk_tasks.append((host_tiles, p0, b0, self.nb_c_1, s1_end))
                seg1 = (lo1, s1_b0s, s1_offs, s1_end, self.nb_c_1, w_l, None, False)
                seg2 = None
            elif self.nb_l_split is not None and 0 < self.nb_l_split < self.nb_l_tot:
                s1_b0s, s1_offs, s1_end = self._segment_steps(
                    b_start=0, b_len=self.nb_l_split, active_len=None, width=self.nb_c_1)
                lo1 = len(chunk_tasks)
                for b0 in s1_b0s:
                    chunk_tasks.append((host_tiles, p0, b0, self.nb_c_1, s1_end))
                seg1 = (lo1, s1_b0s, s1_offs, s1_end, self.nb_c_1, w_l, w_r, True)
                s2_b0s, s2_offs, s2_end = self._segment_steps(
                    b_start=self.nb_l_split, b_len=self.nb_l_tot - self.nb_l_split,
                    active_len=None, width=self.nb_c_2)
                lo2 = len(chunk_tasks)
                for b0 in s2_b0s:
                    chunk_tasks.append((host_tiles, p0, b0, self.nb_c_2, s2_end))
                seg2 = (lo2, s2_b0s, s2_offs, s2_end, self.nb_c_2, w_r, None, False)
            else:
                both_active = (
                    None if (l_len is None or r_len is None)
                    else max(int(l_len), int(r_len))
                )
                s1_b0s, s1_offs, s1_end = self._segment_steps(
                    b_start=0, b_len=self.nb_l_tot, active_len=both_active, width=self.nb_c_1)
                lo1 = len(chunk_tasks)
                for b0 in s1_b0s:
                    chunk_tasks.append((host_tiles, p0, b0, self.nb_c_1, s1_end))
                seg1 = (lo1, s1_b0s, s1_offs, s1_end, self.nb_c_1, w_l, w_r, True)
                seg2 = None
            p_plans.append((p_idx, p0, seg1, seg2))

        n_total = len(chunk_tasks)
        # Pre-resolve all step executables BEFORE submitting async H2D worker
        # tasks so worker-thread device_put never overlaps XLA compilation.
        for _p_idx, _p0, _seg1, _seg2 in p_plans:
            for _seg in (_seg1, _seg2):
                if _seg is not None and _seg[1]:
                    _, _, _, _, _w, _wa, _, _both = _seg
                    self._get_step_ex(
                        width=_w, len_w=int(_wa.shape[0]), w_dtype=_wa.dtype, both=_both)

        with timing.section("zeta_fit.mubatch.host_stage0"):
            executor = self._get_executor() if n_total > 0 else None
            self._active_executor = executor
            D = None
            ph = None
            D_l = None
            D_r = None
            prev_tok = None
            prev_chunk = None
            cur_chunk = None
            nxt_fut = None

            def _submit_task(g_idx: int):
                t_tiles, t_p0, t_b0, t_w, t_end = chunk_tasks[g_idx]
                return executor.submit(
                    self._put_chunk,
                    t_tiles,
                    p0=t_p0,
                    b0=t_b0,
                    width=t_w,
                    slot=(g_idx & 1),
                    zero_small_spinors=zero_small_spinors,
                    eff_end=t_end,
                )

            def _evict_prev() -> None:
                nonlocal prev_tok, prev_chunk
                if prev_tok is not None:
                    prev_tok.block_until_ready()
                    prev_tok = None
                if prev_chunk is not None:
                    if hasattr(prev_chunk, "delete") and not prev_chunk.is_deleted():
                        prev_chunk.delete()
                    prev_chunk = None

            seg1_fb0_dev = self._cached_i32(
                self.band_offset if face_b0_l is None else int(face_b0_l)
            )
            seg2_fb0_dev = (
                self._cached_i32(int(face_b0_r))
                if (self.split_lr_psi and face_b0_r is not None)
                else seg1_fb0_dev
            )

            def _consume_segment(acc, seg_desc, xb_p_cur, p0_dev_cur, face_b0_dev):
                nonlocal prev_tok, prev_chunk, cur_chunk, nxt_fut
                lo_g, abs_b0s, b_offs, eff_end, width, w_a, w_b, both = seg_desc
                if not abs_b0s:
                    return acc
                step_ex = self._get_step_ex(
                    width=width, len_w=int(w_a.shape[0]), w_dtype=w_a.dtype, both=both)
                b0_devs = [self._cached_i32(b0) for b0 in abs_b0s]
                off_devs = [self._cached_i32(off) for off in b_offs]
                hi_devs = [self._cached_i32(min(width, eff_end - b0)) for b0 in abs_b0s]
                for k in range(len(abs_b0s)):
                    g_idx = lo_g + k
                    chunk_err: BaseException | None = None
                    packed_chunk = None
                    try:
                        packed_chunk = nxt_fut.result()
                    except BaseException as exc:  # noqa: BLE001
                        chunk_err = exc
                        self.record_io_error(exc)
                    finally:
                        nxt_fut = None
                    self.agree_io("stage0_chunk", extra_error=chunk_err)
                    # Place worker-packed host buffers on device strictly on the main thread
                    # (ZERO JAX / PJRT off-thread calls!).
                    cur_chunk = self._enqueue_device_chunk(packed_chunk)
                    if self.use_psi_face:
                        if both:
                            acc, tok = step_ex(
                                acc, cur_chunk, psi_nmu_parent, slots, live, p0_dev_cur,
                                w_a, w_b, b0_devs[k], off_devs[k], hi_devs[k], face_b0_dev)
                        else:
                            acc, tok = step_ex(
                                acc, cur_chunk, psi_nmu_parent, slots, live, p0_dev_cur,
                                w_a, b0_devs[k], off_devs[k], hi_devs[k], face_b0_dev)
                    else:
                        if both:
                            acc, tok = step_ex(
                                acc, cur_chunk, kvecs, g3, xmu, live, p0_dev_cur,
                                w_a, w_b, b0_devs[k], off_devs[k], hi_devs[k])
                        else:
                            acc, tok = step_ex(
                                acc, cur_chunk, kvecs, g3, xmu, live, p0_dev_cur,
                                w_a, b0_devs[k], off_devs[k], hi_devs[k])
                    # Bounded 2-slot ring eviction: wait for chunk (g - 1) and free its
                    # slot BEFORE submitting chunk (g + 1) into that same ring slot.
                    # Never drains eagerly at Phase-1 -> Phase-2 or p0 -> p0+1 boundaries!
                    _evict_prev()
                    if g_idx + 1 < n_total:
                        nxt_fut = _submit_task(g_idx + 1)
                    prev_tok = tok
                    prev_chunk = cur_chunk
                    cur_chunk = None
                return acc

            ctx_err: BaseException | None = None
            try:
                if n_total > 0:
                    nxt_fut = _submit_task(0)
                D = None if self.single_chunk else self._zeros_D_ex()
                for p_idx, _p0, seg1, seg2 in p_plans:
                    p0_dev = self._p0_devs[p_idx]
                    ph = None
                    D_l = None
                    D_r = None
                    if self.split_lr_psi:
                        D_l = _consume_segment(self._zeros_d_loc_ex(), seg1, ph, p0_dev, seg1_fb0_dev)
                        inc_val = float(include_l_in_r)
                        if inc_val != 0.0:
                            inc_dev = (
                                self._inc_one_dev if inc_val == 1.0
                                else device_put_process_local_cached(np.float64(inc_val), self.rep)
                            )
                            D_r = self._scale_ex(D_l, inc_dev)
                        else:
                            D_r = self._zeros_d_loc_ex()
                        if seg2 is not None:
                            D_r = _consume_segment(D_r, seg2, ph, p0_dev, seg2_fb0_dev)
                    elif self.equal_windows:
                        D_l = _consume_segment(self._zeros_d_loc_ex(), seg1, ph, p0_dev, seg1_fb0_dev)
                    elif seg2 is not None:
                        D_l, D_r = _consume_segment(
                            (self._zeros_d_loc_ex(), self._zeros_d_loc_ex()), seg1, ph, p0_dev, seg1_fb0_dev)
                        D_r = _consume_segment(D_r, seg2, ph, p0_dev, seg2_fb0_dev)
                    else:
                        D_l, D_r = _consume_segment(
                            (self._zeros_d_loc_ex(), self._zeros_d_loc_ex()), seg1, ph, p0_dev, seg1_fb0_dev)
                    # Drain the final step_ex (and release prev_chunk) BEFORE freeing any
                    # Stage-0 operand or launching scatter.
                    _evict_prev()
                    if ph is not None and hasattr(ph, "delete") and not ph.is_deleted():
                        ph.delete()
                    ph = None
                    if self.single_chunk:
                        D = (self._scatter_ex(D_l) if self.equal_windows
                             else self._scatter_ex(D_l, D_r))
                    else:
                        D = (self._scatter_ex(D, D_l, p0_dev) if self.equal_windows
                             else self._scatter_ex(D, D_l, D_r, p0_dev))
                    # Complete scatter and immediately free Stage-0 buffers before next chunk / planes_ex
                    # (while nxt_fut for p0 + 1's first chunk has already overlapped scatter!).
                    D.block_until_ready()
                    for _d in (D_l, D_r):
                        if _d is not None and hasattr(_d, "delete") and not _d.is_deleted():
                            _d.delete()
                    D_l = D_r = None
            except BaseException as exc:
                ctx_err = exc
                if nxt_fut is not None:
                    if not nxt_fut.cancel():
                        try:
                            nxt_fut.result()
                        except BaseException as _fut_exc:
                            log.debug("RouteGHostPipeline error unwind future drain failed: %s", _fut_exc)
                    nxt_fut = None
                for _arr in (cur_chunk, prev_chunk, ph, D_l, D_r, D):
                    if _arr is not None and hasattr(_arr, "delete") and not _arr.is_deleted():
                        _arr.delete()
                self._shutdown_executor()
                raise
            finally:
                if nxt_fut is not None:
                    if not nxt_fut.cancel():
                        try:
                            nxt_fut.result()
                        except BaseException as _fut_exc:
                            log.debug("RouteGHostPipeline error unwind future drain failed: %s", _fut_exc)
                    nxt_fut = None
                if prev_chunk is not None and hasattr(prev_chunk, "delete") and not prev_chunk.is_deleted():
                    prev_chunk.delete()
                    prev_chunk = None
                self._active_executor = None
                self.agree_io("run_batch", context_error=ctx_err)

        with timing.section("zeta_fit.mubatch.planes") as _sec_planes:
            rows = self.planes_ex(D, kvecs, cyl, zt, unf, lt)
            _sec_planes.watch(rows)
        del D
        return rows

    def _shutdown_executor(self) -> None:
        """Drain and clear the FIFO H2D lane (if live)."""
        self._active_executor = None
        ex = self._executor
        self._executor = None
        if ex is not None:
            ex.shutdown(wait=True)

    def _drain_io_workers(self) -> None:
        self._shutdown_executor()

    def _release_io_resources(self) -> None:
        self._rings.clear()


def make_route_g_kernel(*, mesh: Mesh, kgrid, fft_grid, ns: int, b: int,
                        q_sel, q_axis, q_neg, qvec_frac, n_col: int, n_s: int,
                        plane_from_col, n_pg: int, axis: int, n_src: int, vertices=(0,),
                        c_out: int | None = None, n_blk: int = 1, n_pc: int | None = None,
                        nb_chunk: int | None = None,
                        k_chunk: int | None = None,
                        vertex_terms=None,
                        equal_windows: bool = False,
                        zc_static=None,
                        stop_at: str | None = None,
                        nb_l_split: int | None = None,
                        split_lr_psi: bool = False,
                        use_psi_face: bool = False,
                        face_layout: str = "nmu",
                        dynamic_band_offset: bool = False,
                        on_grid: bool = False,
                        zero_small_spinors: bool = False,
                        band_offset: int = 0,
                        room_bytes: float | int | None = None,
                        allow_stage0_fft_fallback: bool = False):
    """Compile-once executable for one μ batch on route G.

    Returns ``fn(psi_bar, w_l, w_r, kvecs, g3, xmu, live, cyl, zt, unf, lt) -> rows``,
    one ``(Q, b, N_G)`` array per vertex of ``vertices`` at ``P(None, ('x','y'),
    None)`` (μ-owned; rank p owns the batch slots ``p·c + [0, c)``, ``c = b/P``).
    ``vertices`` are the Lorentz channels μ_L of γ̃^{μ_L}: ``(0,)`` for the
    charge fit, ``(1, 2, 3)`` for the three current channels, which share
    every stage but the k-convolution and the accumulate:

    1-3. per chunk of ``n_pc`` raw parents (default all): ``X_B = ψ(r_μ)``
       by a direct DFT of each rank's ψ G slice, one psum; the pair GEMM in
       G space on the rank's slice (:func:`isdf.pair_kernels.pair_projectors_lr`,
       stored ``conj c``); one all-to-all, G split → μ owner (``[L | R]``
       rows owner-major), written into the owner's D̃;
    4. on the owner, per group of ``n_pg`` planes normal to ``axis``: the
       sphere → cylinder gather, the axis DFT onto the planes, the 2D FFT
       and Bloch phase → ``D(k, μ, r_plane)``; the k-convolution
       (``ffi.fft.make_fused_conv_kplane``: the pair convolution on the
       identity plan, reading the 2D FFT output in place and applying the
       Bloch phase and the L/R split on load; the vertex γ̃^{μ_L} on both
       endpoints' output spins, ``(perm, phase)`` attributes of the load);
       LR+RL completion; ``e^{-iq·r}``, forward 2D FFT, the ζ-sphere
       columns and the axis phase accumulate ``Z^{μ_L}_q(μ, G)``.

    Step 4 streams the owner's ``c`` rows in chunks of ``c_out`` (default
    ``c``): the owner's bin holds whole orbits, so ``c`` is set by the widest
    orbit, while the step-4 live set (the all-plane D cylinder, the plane
    group, the k-convolution) scales with ``c_out``, the planned width
    (:func:`gw.gflat_memory_model.route_g_plane_chunk`).  A chunk unfolds its
    rows from the owner's whole-orbit pair projectors, so no row crosses an
    owner.  The D cylinder is built ``n_blk`` blocks of planes at a time
    (default 1: all planes); each block's axis DFT lands on its own planes,
    and the unfold and cylinder gather are redone per block.  Steps 1-3
    stream the parents in chunks of ``n_pc`` (the planner's ``p_chunk``), so
    the owner's D̃ is the only whole-batch source array: no second copy at
    the all-to-all, and X_B is one chunk's.

    Operands: ``psi_bar (n_src, nb, ns, ngk_pad)`` = conj ψ(G) of the raw
    parents, G sharded ``P(None, None, None, ('x','y'))``; ``g3 (n_src,
    ngk_pad, 3)`` Miller index of each parent slot, same G sharding;
    ``kvecs (n_src, 3)``; ``xmu (b, 3)`` fractional coordinates of the batch
    slots and ``live (b,)`` their mask; ``cyl = (cyl_index, cyl_axis)`` of
    :func:`common.wfn_transforms.psi_cylinder_tables` on the CHILDREN's
    spheres, whose third output ``plane_from_col`` (host numpy, static) builds
    the plane transform (:class:`common.fourier_plan.LocalFourierPlan`); ``zt`` =
    :func:`zeta_plane_tables`.
    ``unf = (irr (nk,), sym (nk,), anti (nk,), U (nk, ns, ns), pslot (nk,
    ngk_c), phase (nk, ngk_c), k_child (nk, 3))`` is the typed transport in
    G space (:func:`typed_child_G_tables`) and ``lt = (left_perm (P, n_rows, c),
    left_L (P, n_rows, c, 3))`` each owner's whole-orbit centroid tables,
    sharded over the ranks: the owner unfolds the parents' pair projectors
    ``D̃_k = (U⊗Ū) T[D̃_k̄(perm μ, pslot G) e^{2πi L·k̄} conj(phase)]``,
    the exact Fourier image of the r-space typed transport C_q and the
    faces use.

    ``stop_at`` (debug split timers only: ``'source'`` (steps 1-3),
    ``'planes'``, ``'kconv'``) truncates after that stage with a checksum.
    """
    from isdf.pair_kernels import pair_projectors_lr
    spec = _prepare_route_g_planes_spec(
        mesh=mesh, kgrid=kgrid, fft_grid=fft_grid, ns=ns, b=b,
        q_sel=q_sel, q_axis=q_axis, q_neg=q_neg, qvec_frac=qvec_frac,
        n_col=n_col, n_s=n_s, plane_from_col=plane_from_col, n_pg=n_pg,
        axis=axis, n_src=n_src, vertices=vertices, c_out=c_out, n_blk=n_blk,
        k_chunk=k_chunk, vertex_terms=vertex_terms, equal_windows=equal_windows,
        zc_static=zc_static, stop_at=stop_at,
    )
    P_ = spec['P_']
    c = spec['c']
    n_src = spec['n_src']
    Q = spec['Q']
    equal_windows = spec['equal_windows']
    n_lr = spec['n_lr']
    n_v = spec['n_v']
    n_pc = n_src if n_pc is None else min(int(n_pc), n_src)
    if n_pc < 1:
        raise ValueError(f"make_route_g_kernel: n_pc {n_pc} must be >= 1")
    split_lr_psi = bool(split_lr_psi)
    if split_lr_psi and equal_windows:
        raise ValueError("make_route_g_kernel: split_lr_psi=True requires equal_windows=False")
    nb_l_split_i = None if nb_l_split is None else int(nb_l_split)
    nb_chunk_i = None if nb_chunk is None else max(1, int(nb_chunk))
    use_psi_face = bool(use_psi_face)
    fft_grid_i = tuple(int(v) for v in fft_grid)
    if (not use_psi_face) and (not allow_stage0_fft_fallback) and int(np.prod(fft_grid_i)) >= 32**3:
        raise RuntimeError(
            f"GATE route_g_stage0_fft_fallback: got use_psi_face=False on production "
            f"FFT grid {fft_grid_i} (N={int(np.prod(fft_grid_i)):,}); want live "
            "psi_nmu_parent/accs_y face reuse (use_psi_face=True); why Stage-0 3D FFT/"
            "ES-NUFFT recomputes O(nb * n_batch) transforms; fix pass use_psi_face=True."
        )
    face_layout_s = str(face_layout) if use_psi_face else "nmu"
    if face_layout_s not in ("nmu", "acc_yx"):
        raise ValueError(f"make_route_g_kernel: unknown face_layout={face_layout!r}")
    dyn_off_b = bool(use_psi_face and dynamic_band_offset)
    on_grid = bool(on_grid)
    zero_small_spinors = bool(zero_small_spinors)
    band_offset_i = 0 if dyn_off_b else int(band_offset)
    px_i = int(mesh.shape['x'])
    py_i = int(mesh.shape['y'])
    caps_key = None if room_bytes is None else _route_g_caps('resident', room_bytes)
    key = ('route_g', *spec['spec_key'], int(n_pc), nb_chunk_i,
           nb_l_split_i, split_lr_psi, use_psi_face, on_grid,
           zero_small_spinors, band_offset_i, caps_key, face_layout_s, dyn_off_b)
    hit = _kernel_cache.get(key)
    if hit is not None:
        return hit

    planes_local = _build_route_g_planes_local(spec)
    G_ = P(None, None, None, _XY)
    R_ = P(_XY)
    psi_in_spec = (G_, G_) if split_lr_psi else G_
    if use_psi_face:
        src5_spec = P(None, None, None, ('y', 'x')) if face_layout_s == "acc_yx" else P(None, 'x', None, 'y')
    else:
        src5_spec = P(None, _XY, None)
    xmu_spec = ((P(), P(), P()) if split_lr_psi else (P(), P())) if dyn_off_b else P()
    base_in_specs = (psi_in_spec, P(), P(), P(), src5_spec, xmu_spec, P(), P(), P(),
                     P(), (R_, R_))
    in_specs = (*base_in_specs, P()) if split_lr_psi else base_in_specs

    def _run_local(psi_bar, w_l, w_r, kvecs, g3, xmu, live, cyl, zt, unf, lt,
                   include_l_in_r=None):
        _, _, zflat = zt
        n_g = int(zflat.shape[-1])
        chk = lambda a: (jnp.zeros((Q, c, n_g), jnp.complex128) + jnp.sum(jnp.abs(a)),) * n_v
        if split_lr_psi:
            ngk_l = int(psi_bar[0].shape[-1])
            nb_l_tot = int(psi_bar[0].shape[1])
            nb_r_tot = int(psi_bar[1].shape[1])
        else:
            ngk_l = int(psi_bar.shape[-1])
            nb_l_tot = int(psi_bar.shape[1])
            nb_r_tot = nb_l_tot

        n_pc_eff = (
            route_g_parent_chunk_width(
                n_src=n_src, n_pc=n_pc, ns=ns, b=b, ngk_l=ngk_l,
                nb_tot=max(nb_l_tot, nb_r_tot), psi_source='resident',
                room_bytes=room_bytes,
            )
            if nb_chunk_i is None else n_pc
        )
        # The last parent chunk starts early; its repeated parents rewrite the same rows.
        p0s_eff = np.minimum(
            np.arange(-(-n_src // n_pc_eff)) * n_pc_eff, n_src - n_pc_eff
        ).astype(np.int32)
        nb_c_1, nb_c_2 = route_g_band_chunk_widths(
            n_pc=n_pc_eff, ns=ns, b=b, ngk_l=ngk_l, nb_tot=nb_l_tot,
            nb_l_split=nb_l_split_i, nb_r_tot=(nb_r_tot if split_lr_psi else None),
            nb_chunk=nb_chunk_i, equal_windows=equal_windows,
            split_lr_psi=split_lr_psi, room_bytes=room_bytes)

        def source(D, p0):
            """Steps 1-3 for the n_pc_eff parents from p0, written into the owner's D̃."""
            sl = lambda a: jax.lax.dynamic_slice_in_dim(a, p0, n_pc_eff, axis=0)
            if not use_psi_face:
                kvecs_p = sl(kvecs)
                g3_p = sl(g3)

            def _fetch_psi(src, b0, width):
                if int(src.shape[1]) == width:
                    return src
                return jax.lax.dynamic_slice_in_dim(src, b0, width, axis=1)

            def _eval_xb(psi_c, b0, width, face_b0=band_offset_i):
                if use_psi_face:
                    # Fast O(width) path: band-chunked gather directly from resident
                    # psi_nmu_parent or live Tier-3 accs_y (g3 arg = psi_face, xmu arg = slots).
                    # Zero FFTs, zero direct-DFT phase GEMMs, zero O(nb_face) xb_p_x!
                    slots_arg = xmu[0] if dyn_off_b else xmu
                    return _gather_xb_chunk_from_face(
                        g3, slots_arg, live, p0, b0, width,
                        n_pc=n_pc_eff, ns=ns, px=px_i, py=py_i,
                        zero_small_spinors=zero_small_spinors,
                        band_offset=face_b0,
                        face_layout=face_layout_s)
                return _eval_xb_via_sphere_fft(
                    psi_c, g3_p, kvecs_p, xmu, live,
                    fft_grid=fft_grid_i, mesh=mesh, on_grid=on_grid)

            def _x_and_gemm_one(psi_c, w_c, b0, width, face_b0=band_offset_i):
                x_t = jnp.transpose(_eval_xb(psi_c, b0, width, face_b0=face_b0), (0, 2, 3, 1))
                return jnp.einsum('kamn,kndr->kamdr', x_t * w_c, psi_c)

            def _x_and_gemm_lr(psi_c, wl_c, wr_c, b0, width, face_b0=band_offset_i):
                return pair_projectors_lr(_eval_xb(psi_c, b0, width, face_b0=face_b0), psi_c, wl_c, wr_c)

            def _scan_band_range(src, w_a, w_b, b_start, b_len, width, d_init, *, both: bool, face_b0=band_offset_i):
                if b_len <= width:
                    b0 = jnp.int32(b_start)
                    psi_c = _fetch_psi(src, b0, b_len)
                    wa_c = (w_a if (b_start == 0 and int(w_a.shape[0]) == b_len)
                            else jax.lax.dynamic_slice_in_dim(w_a, b0, b_len, axis=0))
                    if both:
                        wb_c = (w_b if (b_start == 0 and int(w_b.shape[0]) == b_len)
                                else jax.lax.dynamic_slice_in_dim(w_b, b0, b_len, axis=0))
                        dl_c, dr_c = _x_and_gemm_lr(psi_c, wa_c, wb_c, b0, b_len, face_b0=face_b0)
                        return ((dl_c, dr_c) if d_init is None
                                else (d_init[0] + dl_c, d_init[1] + dr_c))
                    d_c = _x_and_gemm_one(psi_c, wa_c, b0, b_len, face_b0=face_b0)
                    return d_c if d_init is None else d_init + d_c
                # Band-chunk X_B and psi_c so both stay O(1) in nb at 10,000+ bands.
                n_bch = -(-b_len // width)
                rel_starts = np.arange(n_bch, dtype=np.int32) * width
                rel_b0s = np.minimum(rel_starts, b_len - width).astype(np.int32)
                b_offs = (rel_starts - rel_b0s).astype(np.int32)
                abs_b0s = (rel_b0s + int(b_start)).astype(np.int32)
                b_idx = jnp.arange(width, dtype=jnp.int32)

                def band_step(acc, step):
                    b0, off = step
                    psi_c = _fetch_psi(src, b0, width)
                    mask = (b_idx >= off).astype(w_a.dtype)
                    wa_c = jax.lax.dynamic_slice_in_dim(w_a, b0, width, axis=0) * mask
                    if both:
                        wb_c = jax.lax.dynamic_slice_in_dim(w_b, b0, width, axis=0) * mask
                        dl_c, dr_c = _x_and_gemm_lr(psi_c, wa_c, wb_c, b0, width, face_b0=face_b0)
                        return (acc[0] + dl_c, acc[1] + dr_c), None
                    d_c = _x_and_gemm_one(psi_c, wa_c, b0, width, face_b0=face_b0)
                    return acc + d_c, None

                if d_init is None:
                    d_zero = jnp.zeros((n_pc_eff, ns, b, ns, ngk_l), jnp.complex128)
                    init_carry = (d_zero, d_zero) if both else d_zero
                else:
                    init_carry = d_init
                out_d, _ = jax.lax.scan(
                    band_step, init_carry,
                    (jnp.asarray(abs_b0s), jnp.asarray(b_offs)), unroll=1)
                return out_d

            fb0_l = xmu[1] if dyn_off_b else band_offset_i
            fb0_r = xmu[2] if (dyn_off_b and split_lr_psi) else fb0_l
            if split_lr_psi:
                # Tier 3 2-phase scan: Scan 1 over psi_L -> D_l; D_r starts from
                # include_l_in_r * D_l, then Scan 2 over psi_R_slab updates D_r ONLY.
                src_l = sl(psi_bar[0])
                src_r = sl(psi_bar[1])
                D_l = _scan_band_range(src_l, w_l, None, 0, nb_l_tot, nb_c_1, None, both=False, face_b0=fb0_l)
                d_zero = jnp.zeros_like(D_l)
                inc = jnp.asarray(include_l_in_r, dtype=jnp.float64)
                D_r0 = jnp.where(inc != 0.0, inc * D_l, d_zero)
                D_r = _scan_band_range(src_r, w_r, None, 0, nb_r_tot, nb_c_2, D_r0, both=False, face_b0=fb0_r)
                Ds = (D_l, D_r)
            elif equal_windows:
                src = sl(psi_bar)
                Ds = (_scan_band_range(src, w_l, None, 0, nb_l_tot, nb_c_1, None, both=False, face_b0=fb0_l),)
            elif nb_l_split_i is not None and 0 < nb_l_split_i < nb_l_tot:
                # 2-phase Stage-0 scan: Scan 1 over [0, nb_l_split) updates (D_l, D_r);
                # Scan 2 over [nb_l_split, nb_tot) updates D_r ONLY (skips zero w_l GEMM).
                src = sl(psi_bar)
                D_l, D_r = _scan_band_range(
                    src, w_l, w_r, 0, nb_l_split_i, nb_c_1, None, both=True, face_b0=fb0_l)
                D_r = _scan_band_range(
                    src, w_r, None, nb_l_split_i, nb_l_tot - nb_l_split_i, nb_c_2, D_r, both=False, face_b0=fb0_l)
                Ds = (D_l, D_r)
            else:
                src = sl(psi_bar)
                Ds = _scan_band_range(src, w_l, w_r, 0, nb_l_tot, nb_c_1, None, both=True, face_b0=fb0_l)

            # 3. one all-to-all: G split -> μ owners, [L | R] (or [L] for equal_windows) owner-major
            if equal_windows:
                d = Ds[0].reshape(n_pc_eff, ns, P_ * c, ns, -1)
            else:
                d = jnp.stack(Ds, axis=2).reshape(n_pc_eff, ns, 2, P_, c, ns, -1)
                d = jnp.moveaxis(d, 3, 2).reshape(n_pc_eff, ns, P_ * 2 * c, ns, -1)
            d = lxkit.all_to_all(d, _XY, split_axis=2, concat_axis=4, tiled=True)
            return jax.lax.dynamic_update_slice_in_dim(D, d, p0, axis=0), None

        # The owner's D̃, with the empty sphere slot's zero column built in.
        D = jnp.zeros((n_src, ns, n_lr * c, ns, P_ * ngk_l + 1), jnp.complex128)
        D, _ = jax.lax.scan(source, D, jnp.asarray(p0s_eff), unroll=1)
        if stop_at == 'source':
            return chk(D)
        return planes_local(D, kvecs, cyl, zt, unf, lt)

    if split_lr_psi:
        @partial(shard_map, mesh=mesh, in_specs=in_specs,
                 out_specs=(P(None, _XY, None),) * n_v, check_vma=False)
        def _local(psi_bar, w_l, w_r, kvecs, g3, xmu, live, cyl, zt, unf, lt, include_l_in_r):
            return _run_local(psi_bar, w_l, w_r, kvecs, g3, xmu, live, cyl, zt, unf, lt,
                              include_l_in_r=include_l_in_r)
    else:
        @partial(shard_map, mesh=mesh, in_specs=in_specs,
                 out_specs=(P(None, _XY, None),) * n_v, check_vma=False)
        def _local(psi_bar, w_l, w_r, kvecs, g3, xmu, live, cyl, zt, unf, lt):
            return _run_local(psi_bar, w_l, w_r, kvecs, g3, xmu, live, cyl, zt, unf, lt)

    fn = jax.jit(_local)
    _kernel_cache[key] = fn
    return fn

