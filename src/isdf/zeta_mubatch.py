"""μ-batch ζ fit, route G: Z_q(G) by centroid batches; see docs/architecture/zeta_fit_mubatch.md.

Per μ batch ``B``, with conj ψ(G) of the full zone sharded over G slots:

    per chunk of raw parents, into the owner's D̃:
    X_B = ψ_{nks}(r_μ)                        one psum of the ranks' partial DFTs
    D̃^X_k(a, μ, b, G) = Σ_n w^X_n X_{nka}(r_μ) conj c_{nkb}(G)   (G-space GEMM, local)
    one all-to-all: G split → μ owner (rank p owns batch slots p·c + [0, c))
    on the owner, per plane group: cylinder → planes → D(k, μ, r_plane);
        Z_q(μ, r) = ffi.fft.make_fused_conv_kplane(D, Bloch phase), the pair
        convolution on the identity plan read from the plane FFT output;
        LR+RL completion; e^{-iq·r}, 2D FFT, ζ-sphere columns, axis phase
        accumulate Z_q(μ, G)

``Z_q(G)`` is written once into :class:`ZStore` (pageable host tiles or a
slab_io file); no accumulator over r and no distributed FFT exist.  ``C_q⁺``
acts on μ only, so it is applied afterwards on the sphere, G tile by G tile:
``ζ_q(G) = C_q⁺ Z_q(G)`` (:class:`ZetaG`, through :mod:`isdf.cplus`).
"""
from __future__ import annotations

import math
import time
from functools import partial
from typing import NamedTuple

import numpy as np
import jax
from lxkit import ordered_psum
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from jax import shard_map
from jax.experimental import io_callback
from common.wfn_transforms import _plane_geometry
from common.log import get_logger, record
from runtime.padding import pad_to_axis, padded_axis

log = get_logger(__name__)

_XY = ('x', 'y')
_kernel_cache: dict = {}

# Module-level host ψ(G) reader registry for Route-G Tier 2 / Tier 3 io_callback.
# Kernels NEVER close over host arrays; every compiled executable calls the single
# static `_dispatch_host_psi` with a traced int32 `slot_id`, guaranteeing identical
# MLIR across ranks, compile-agreement safety, and persistent compile-cache hits.
_HOST_PSI_REGISTRY: dict[int, object] = {}
_HOST_PSI_NEXT_ID: int = 1


def register_host_psi_reader(reader_fn) -> int:
    """Register a host-tile reader for Route-G streaming; pair with :func:`unregister_host_psi_reader`."""
    global _HOST_PSI_NEXT_ID
    slot_id = _HOST_PSI_NEXT_ID
    _HOST_PSI_NEXT_ID += 1
    _HOST_PSI_REGISTRY[slot_id] = reader_fn
    return slot_id


def unregister_host_psi_reader(slot_id: int) -> None:
    """Unregister a host-tile reader so its host arrays can be reclaimed."""
    _HOST_PSI_REGISTRY.pop(int(slot_id), None)


def _dispatch_host_psi(slot_id, x_idx, y_idx, p0, b0):
    """Static io_callback entry point (identical Python callable on every rank/run)."""
    fn = _HOST_PSI_REGISTRY[int(slot_id)]
    return fn(int(x_idx), int(y_idx), int(p0), int(b0))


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
) -> tuple[int, int]:
    """Return ``(nb_c_1, nb_c_2)`` Stage-0 band-chunk widths matching :func:`make_route_g_kernel`.

    Caps ``nb_cap`` by both ``X_B`` (``<= TILE_BYTES // 8``) and ``psi_c``
    (``<= TILE_BYTES // 4``) so ``psi_c + conj(psi_c) <= TILE_BYTES // 2`` across
    Tiers 1, 2, and 3.
    """
    from runtime.tiles import TILE_BYTES
    xb_per_band = max(1, 16 * int(n_pc) * int(ns) * int(b))
    psi_per_band = max(1, 16 * int(n_pc) * int(ns) * max(1, int(ngk_l)))
    if nb_chunk is None:
        nb_cap = max(1, min((TILE_BYTES // 8) // xb_per_band,
                            (TILE_BYTES // 4) // psi_per_band))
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


def make_host_psi_reader(
    host_tiles: dict,
    *,
    n_pc: int,
    nb_c: int,
    nb_l_split: int | None = None,
    nb_c_r: int | None = None,
    ns_out: int | None = None,
    zero_small_spinors: bool = False,
):
    """Build a read-only ``(x_idx, y_idx, p0, b0) -> ndarray`` slice callback for ``host_tiles``."""
    n_pc_i = int(n_pc)
    nb_c_i = int(nb_c)
    nb_c_r_i = nb_c_i if nb_c_r is None else int(nb_c_r)
    split_i = None if nb_l_split is None else int(nb_l_split)
    ns_req = None if ns_out is None else int(ns_out)
    zero_small = bool(zero_small_spinors)

    def _read(x_idx: int, y_idx: int, p0: int, b0: int) -> np.ndarray:
        tile = host_tiles[(x_idx, y_idx)]
        width = nb_c_i if (split_i is None or b0 < split_i) else nb_c_r_i
        ns_eff = int(tile.shape[2]) if ns_req is None else ns_req
        avail = max(0, min(width, int(tile.shape[1]) - b0))
        if avail == width and not (zero_small and ns_eff == 4):
            return np.ascontiguousarray(
                tile[p0:p0 + n_pc_i, b0:b0 + width, :ns_eff, :],
                dtype=np.complex128)
        out = np.zeros((n_pc_i, width, ns_eff, int(tile.shape[3])), dtype=np.complex128)
        if avail > 0:
            out[:, :avail, :, :] = tile[p0:p0 + n_pc_i, b0:b0 + avail, :ns_eff, :]
            if zero_small and ns_eff == 4:
                out[:, :avail, 2:, :] = 0.0
        return out

    return _read


def _mesh_size(mesh: Mesh) -> int:
    return int(mesh.shape['x']) * int(mesh.shape['y'])


def _mesh_id(mesh: Mesh) -> tuple:
    return (tuple(mesh.axis_names), tuple(int(v) for v in mesh.devices.shape),
            tuple(int(d.id) for d in mesh.devices.flat))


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


def _is_x_local_pfs(pfs: np.ndarray, px: int, slots: int) -> bool:
    """True when every active centroid in x-shard ``rx`` reads from x-shard ``rx``."""
    px = int(px)
    if px <= 1:
        return True
    mu_pad = int(pfs.shape[0])
    if mu_pad % px != 0 or int(slots) % px != 0:
        return False
    mu_x = mu_pad // px
    slots_x = int(slots) // px
    if slots_x <= 0:
        return False
    arr = np.asarray(pfs, dtype=np.int64).reshape(px, mu_x)
    live = arr >= 0
    if not np.any(live):
        return True
    owners = arr // slots_x
    want = np.arange(px, dtype=np.int64)[:, None]
    return bool(np.all(np.where(live, (arr < int(slots)) & (owners == want), True)))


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


_BEST_ORBIT_BATCHES_CACHE: dict = {}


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
    cache_key = (id(plan), int(mu_pad), int(n_ranks), c_top, int(sizes.size), int(sizes.sum()), x_key)
    hit = _BEST_ORBIT_BATCHES_CACHE.get(cache_key)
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
    if len(_BEST_ORBIT_BATCHES_CACHE) >= 32:
        _BEST_ORBIT_BATCHES_CACHE.pop(next(iter(_BEST_ORBIT_BATCHES_CACHE)))
    _BEST_ORBIT_BATCHES_CACHE[cache_key] = result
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
                        psi_source: str = 'resident',
                        psi_local_shape: tuple[int, int, int, int] | None = None,
                        nb_l_split: int | None = None,
                        split_lr_psi: bool = False,
                        psi_r_local_shape: tuple[int, int, int, int] | None = None):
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
    from isdf.core import _conv_kpair_static_gamma, _is_fft_negation
    from isdf.pair_kernels import pair_projectors_lr
    from common.fft_helpers import make_fused_conv_kplane
    from common.fourier_plan import LocalFourierPlan
    from common.gamma_matrices import gamma_perm_phase
    P_ = _mesh_size(mesh)
    if b % P_:
        raise ValueError(f"make_route_g_kernel: batch {b} must be a multiple of P={P_}")
    c = b // P_
    c_out = c if c_out is None else int(c_out)
    if not 1 <= c_out <= c:
        raise ValueError(f"make_route_g_kernel: c_out {c_out} must be in [1, c={c}]")
    n_ch = -(-c // c_out)
    n_src = int(n_src)
    n_pc = n_src if n_pc is None else min(int(n_pc), n_src)
    if n_pc < 1:
        raise ValueError(f"make_route_g_kernel: n_pc {n_pc} must be >= 1")
    # The last parent chunk starts early; its repeated parents rewrite the same rows.
    p0s = np.minimum(np.arange(-(-n_src // n_pc)) * n_pc, n_src - n_pc).astype(np.int32)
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
    # None: equal L/R windows, the pair equations are already symmetric.
    q_neg = None if q_neg is None else np.asarray(q_neg, dtype=np.int32)
    qv = np.asarray(qvec_frac, dtype=np.float64)
    vertices = tuple(int(v) for v in vertices)
    if not vertices or any(v not in (0, 1, 2, 3) for v in vertices):
        raise ValueError(f"make_route_g_kernel: vertices {vertices} must be μ_L in 0..3")
    equal_windows = bool(equal_windows)
    n_lr = 1 if equal_windows else 2
    fft_close = (q_neg is not None) and _is_fft_negation(q_neg, kgrid)
    in_kernel_close = (stop_at != 'kconv') and fft_close
    in_kernel_qsel = q_sel if (stop_at != 'kconv' and (q_neg is None or fft_close)) else None
    if vertex_terms is None:
        vertex_terms = tuple(((1.0, v, v),) for v in vertices)
    vertex_terms = tuple(tuple((complex(w), int(i), int(j)) for w, i, j in t)
                         for t in vertex_terms)
    if len(vertex_terms) != len(vertices):
        raise ValueError("make_route_g_kernel: one vertex_terms entry per channel")
    pairs = sorted({(i, j) for t in vertex_terms for _, i, j in t})
    # Batch up to 4 (i, j) vertices per Mode 6 call so inverse FFTs of D are shared.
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
                close_conj=in_kernel_close, equal_windows=equal_windows, q_sel=in_kernel_qsel)
        else:
            kfn = make_fused_conv_kplane(
                mesh, kgrid, ns, vertices=vspecs,
                close_conj=in_kernel_close, equal_windows=equal_windows, q_sel=in_kernel_qsel)
        batch_kernels.append((pb, kfn))
    n_v = len(vertices)
    ib = (np.arange(ps) // n_c).astype(np.float64)
    ic = (np.arange(ps) % n_c).astype(np.float64)
    pfc = np.asarray(plane_from_col, dtype=np.int32).reshape(ps)
    # Cylinder -> FFT'd planes in one plan: the zero plane is never written
    # (the gather-on-load kernel; its XLA route is the run concatenate).
    plane_fft = LocalFourierPlan((n_b, n_c), (-2, -1), sign=-1, norm='backward',
                                 in_gather=(pfc, n_col), mesh=mesh)
    # Adjoint Z * qin -> 2D FFT -> take(zc): fold separable Bloch phase qin directly into
    # LocalFourierPlan (eliminates 1 full-plane HBM pass) and prune output to zc's bounding
    # box when zc_static is known at compile time.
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
    from runtime.tiles import TILE_BYTES
    if psi_source not in ('resident', 'host'):
        raise ValueError(f"make_route_g_kernel: psi_source must be 'resident' or 'host', got {psi_source!r}")
    split_lr_psi = bool(split_lr_psi)
    if split_lr_psi and equal_windows:
        raise ValueError("make_route_g_kernel: split_lr_psi=True requires equal_windows=False")
    psi_l_sh = None if psi_local_shape is None else tuple(int(v) for v in psi_local_shape)
    psi_r_sh = None if psi_r_local_shape is None else tuple(int(v) for v in psi_r_local_shape)
    if psi_source == 'host':
        if psi_l_sh is None or len(psi_l_sh) != 4:
            raise ValueError(
                "make_route_g_kernel(psi_source='host') requires 4-tuple psi_local_shape=(n_src, nb, ns, ngk_l)")
        if split_lr_psi and (psi_r_sh is None or len(psi_r_sh) != 4):
            raise ValueError(
                "make_route_g_kernel(psi_source='host', split_lr_psi=True) requires 4-tuple psi_r_local_shape")
    nb_l_split_i = None if nb_l_split is None else int(nb_l_split)
    nb_chunk_i = None if nb_chunk is None else max(1, int(nb_chunk))
    # Byte-driven child-k chunk size for cylinder unfold + axial DFT (zero hardcoded tile sizes):
    # replaces the serial per-k lax.scan with fat batched unfold + Tensor-Core GEMMs while
    # keeping scratch strictly bounded by TILE_BYTES // 4.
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
    key = ('route_g', _mesh_id(mesh), tuple(kgrid), tuple(fft_grid), ns, b,
           hash(q_sel.tobytes()), q_axis,
           None if q_neg is None else hash(q_neg.tobytes()), hash(qv.tobytes()),
           int(n_col), int(n_s), hash(pfc.tobytes()), int(n_pg), int(axis), int(n_src),
           vertices, vertex_terms, c_out, n_blk, n_pc, nb_chunk_i, int(TILE_BYTES), k_ch,
           equal_windows,
           None if zc_compact is None else hash(zc_compact.tobytes()), stop_at,
           psi_source, psi_l_sh, nb_l_split_i, split_lr_psi, psi_r_sh)
    hit = _kernel_cache.get(key)
    if hit is not None:
        return hit

    G_ = P(None, None, None, _XY)
    R_ = P(_XY)
    if psi_source == 'host':
        psi_in_spec = (P(), P()) if split_lr_psi else P()
    else:
        psi_in_spec = (G_, G_) if split_lr_psi else G_
    base_in_specs = (psi_in_spec, P(), P(), P(), P(None, _XY, None), P(), P(), P(), P(),
                     P(), (R_, R_))
    in_specs = (*base_in_specs, P()) if split_lr_psi else base_in_specs

    def _run_local(psi_bar, w_l, w_r, kvecs, g3, xmu, live, cyl, zt, unf, lt,
                   include_l_in_r=None):
        ci, cax = cyl
        zc, za, zflat = zt
        irr, sym, anti, U, pslot, phase, kch = unf
        lperm, lL = lt[0][0], lt[1][0]                    # this owner's orbits
        n_g = int(zflat.shape[-1])
        chk = lambda a: (jnp.zeros((Q, c, n_g), jnp.complex128) + jnp.sum(jnp.abs(a)),) * n_v
        if psi_source == 'host':
            ngk_l = int(psi_l_sh[3])
            nb_l_tot = int(psi_l_sh[1])
            nb_r_tot = int(psi_r_sh[1]) if split_lr_psi else nb_l_tot
        elif split_lr_psi:
            ngk_l = int(psi_bar[0].shape[-1])
            nb_l_tot = int(psi_bar[0].shape[1])
            nb_r_tot = int(psi_bar[1].shape[1])
        else:
            ngk_l = int(psi_bar.shape[-1])
            nb_l_tot = int(psi_bar.shape[1])
            nb_r_tot = nb_l_tot

        nb_c_1, nb_c_2 = route_g_band_chunk_widths(
            n_pc=n_pc, ns=ns, b=b, ngk_l=ngk_l, nb_tot=nb_l_tot,
            nb_l_split=nb_l_split_i, nb_r_tot=(nb_r_tot if split_lr_psi else None),
            nb_chunk=nb_chunk_i, equal_windows=equal_windows,
            split_lr_psi=split_lr_psi)

        def source(D, p0):
            """Steps 1-3 for the n_pc parents from p0, written into the owner's D̃."""
            sl = lambda a: jax.lax.dynamic_slice_in_dim(a, p0, n_pc, axis=0)
            # 1-2. X_B = ψ_{nks}(r_μ) = Σ_G c e^{2πi(k+G)·x_μ}/√N, one psum, then G-space pair GEMM.
            kg = sl(kvecs)[:, None, :] + sl(g3).astype(jnp.float64)     # (k, Gp, 3)
            ph = jnp.exp(2j * jnp.pi * jnp.einsum('kgd,md->kgm', kg, xmu))

            def _fetch_psi(src, b0, width):
                if psi_source == 'host':
                    x_idx = jax.lax.axis_index('x')
                    y_idx = jax.lax.axis_index('y')
                    psi_sds = jax.ShapeDtypeStruct((n_pc, width, ns, ngk_l), jnp.complex128)
                    return io_callback(
                        _dispatch_host_psi, psi_sds, src, x_idx, y_idx, p0, b0,
                        ordered=False)
                if int(src.shape[1]) == width:
                    return src
                return jax.lax.dynamic_slice_in_dim(src, b0, width, axis=1)

            def _eval_xb(psi_c):
                X_c = jnp.einsum('knsg,kgm->knsm', jnp.conj(psi_c), ph) / np.sqrt(N)
                return ordered_psum(X_c, _XY) * live[None, None, None, :]

            def _x_and_gemm_one(psi_c, w_c):
                x_t = jnp.transpose(_eval_xb(psi_c), (0, 2, 3, 1))
                return jnp.einsum('kamn,kndr->kamdr', x_t * w_c, psi_c)

            def _x_and_gemm_lr(psi_c, wl_c, wr_c):
                return pair_projectors_lr(_eval_xb(psi_c), psi_c, wl_c, wr_c)

            def _scan_band_range(src, w_a, w_b, b_start, b_len, width, d_init, *, both: bool):
                if b_len <= width:
                    b0 = jnp.int32(b_start)
                    psi_c = _fetch_psi(src, b0, b_len)
                    wa_c = (w_a if (b_start == 0 and int(w_a.shape[0]) == b_len)
                            else jax.lax.dynamic_slice_in_dim(w_a, b0, b_len, axis=0))
                    if both:
                        wb_c = (w_b if (b_start == 0 and int(w_b.shape[0]) == b_len)
                                else jax.lax.dynamic_slice_in_dim(w_b, b0, b_len, axis=0))
                        dl_c, dr_c = _x_and_gemm_lr(psi_c, wa_c, wb_c)
                        return ((dl_c, dr_c) if d_init is None
                                else (d_init[0] + dl_c, d_init[1] + dr_c))
                    d_c = _x_and_gemm_one(psi_c, wa_c)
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
                        dl_c, dr_c = _x_and_gemm_lr(psi_c, wa_c, wb_c)
                        return (acc[0] + dl_c, acc[1] + dr_c), None
                    d_c = _x_and_gemm_one(psi_c, wa_c)
                    return acc + d_c, None

                if d_init is None:
                    d_zero = jnp.zeros((n_pc, ns, b, ns, ngk_l), jnp.complex128)
                    init_carry = (d_zero, d_zero) if both else d_zero
                else:
                    init_carry = d_init
                out_d, _ = jax.lax.scan(
                    band_step, init_carry,
                    (jnp.asarray(abs_b0s), jnp.asarray(b_offs)), unroll=1)
                return out_d

            if split_lr_psi:
                # Tier 3 2-phase scan: Scan 1 over psi_L -> D_l; D_r starts from
                # include_l_in_r * D_l, then Scan 2 over psi_R_slab updates D_r ONLY.
                src_l = psi_bar[0] if psi_source == 'host' else sl(psi_bar[0])
                src_r = psi_bar[1] if psi_source == 'host' else sl(psi_bar[1])
                D_l = _scan_band_range(src_l, w_l, None, 0, nb_l_tot, nb_c_1, None, both=False)
                d_zero = jnp.zeros_like(D_l)
                inc = jnp.asarray(include_l_in_r, dtype=jnp.float64)
                D_r0 = jnp.where(inc != 0.0, inc * D_l, d_zero)
                D_r = _scan_band_range(src_r, w_r, None, 0, nb_r_tot, nb_c_2, D_r0, both=False)
                Ds = (D_l, D_r)
            elif equal_windows:
                src = psi_bar if psi_source == 'host' else sl(psi_bar)
                Ds = (_scan_band_range(src, w_l, None, 0, nb_l_tot, nb_c_1, None, both=False),)
            elif nb_l_split_i is not None and 0 < nb_l_split_i < nb_l_tot:
                # 2-phase Stage-0 scan: Scan 1 over [0, nb_l_split) updates (D_l, D_r);
                # Scan 2 over [nb_l_split, nb_tot) updates D_r ONLY (skips zero w_l GEMM).
                src = psi_bar if psi_source == 'host' else sl(psi_bar)
                D_l, D_r = _scan_band_range(
                    src, w_l, w_r, 0, nb_l_split_i, nb_c_1, None, both=True)
                D_r = _scan_band_range(
                    src, w_r, None, nb_l_split_i, nb_l_tot - nb_l_split_i, nb_c_2, D_r, both=False)
                Ds = (D_l, D_r)
            else:
                src = psi_bar if psi_source == 'host' else sl(psi_bar)
                Ds = _scan_band_range(src, w_l, w_r, 0, nb_l_tot, nb_c_1, None, both=True)

            # 3. one all-to-all: G split -> μ owners, [L | R] (or [L] for equal_windows) owner-major
            if equal_windows:
                d = Ds[0].reshape(n_pc, ns, P_ * c, ns, -1)
            else:
                d = jnp.stack(Ds, axis=2).reshape(n_pc, ns, 2, P_, c, ns, -1)
                d = jnp.moveaxis(d, 3, 2).reshape(n_pc, ns, P_ * 2 * c, ns, -1)
            d = jax.lax.all_to_all(d, _XY, split_axis=2, concat_axis=4, tiled=True)
            return jax.lax.dynamic_update_slice_in_dim(D, d, p0, axis=0), None

        # The owner's D̃, with the empty sphere slot's zero column built in.
        D = jnp.zeros((n_src, ns, n_lr * c, ns, P_ * ngk_l + 1), jnp.complex128)
        D, _ = jax.lax.scan(source, D, jnp.asarray(p0s), unroll=1)
        if stop_at == 'source':
            return chk(D)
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
                    out = []
                    zp = {}
                    for pb, kfn in batch_kernels:
                        # Mode 6 applies Bloch phase, L|R split, multi-vertex (<=4), exact
                        # conjugation-closure 2*Re(accum), and q_sel IBZ pruning in one pass!
                        Zb = kfn(d, bl)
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


# ---------------------------------------------------------------------------
# The Z store: write-once batches, streamed G tiles
# ---------------------------------------------------------------------------

def _reorder_rank_major(x, P_: int, n_batch: int, c: int, mu_pad: int, axis: int):
    """μ axis in (rank, batch, j) order → packed (batch, rank, j), cut to ``mu_pad``."""
    sh = x.shape
    x = x.reshape(*sh[:axis], P_, n_batch, c, *sh[axis + 1:])
    x = jnp.swapaxes(x, axis, axis + 1)
    x = x.reshape(*sh[:axis], P_ * n_batch * c, *sh[axis + 1:])
    return jax.lax.slice_in_dim(x, 0, mu_pad, axis=axis)


def _local_bytes(values):
    """Bytes of the actual per-device carriers, including every padded slot."""
    return sum(math.prod(v.sharding.shard_shape(v.shape)) * np.dtype(v.dtype).itemsize
               for v in jax.tree.leaves(values))


_phase_futures: dict = {}


def _compile_phase(fn, *args, ahead: bool = False):
    """Compile a phase and retain its output geometry without allocating its arrays."""
    key = ('compiled_phase', fn, tuple((tuple(a.shape), str(a.dtype), a.sharding,
                                       bool(getattr(a, 'weak_type', False)))
                                      for a in jax.tree.leaves(args)))
    if ahead:
        if key not in _kernel_cache and key not in _phase_futures:
            from common.jax_compile_cache import compile_ahead
            _phase_futures[key] = compile_ahead(fn, *args)
        return _phase_futures.get(key)
    if key not in _kernel_cache:
        fut = _phase_futures.pop(key, None)
        executable = fut.result() if fut is not None else fn.lower(*args).compile()
        shapes = jax.tree.map(
            lambda a, s: jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=s),
            jax.eval_shape(fn, *args), executable.output_shardings)
        _kernel_cache[key] = executable, shapes
    return _kernel_cache[key]


#: Per-rank local byte ceiling below which carry zero buffers allocate via
#: ``device_put_process_tiles`` (0 XLA compiles).
_ZERO_TILE_BYTES = 16 << 20


class _LocalZeros:
    """Zero-compile carry allocator matching ``_zero_program``'s call & pricing API."""

    def __init__(self, shapes):
        self._shapes = shapes
        self._local_bytes = int(_local_bytes(shapes))
        self._local_bytes_exact = self._local_bytes

    def memory_analysis(self):
        from types import SimpleNamespace
        return SimpleNamespace(
            output_size_in_bytes=self._local_bytes,
            temp_size_in_bytes=0,
            argument_size_in_bytes=0,
            alias_size_in_bytes=0,
            generated_code_size_in_bytes=0,
        )

    def as_text(self):
        return ""

    def __call__(self):
        from common.collectives import device_put_process_tiles

        def _alloc(a):
            if a is None:
                return None
            ls = tuple(int(s) for s in a.sharding.shard_shape(a.shape))
            buf = np.zeros(ls, dtype=np.dtype(a.dtype))
            return device_put_process_tiles(a.shape, a.sharding, lambda _idx: buf)

        return jax.tree.map(_alloc, self._shapes, is_leaf=lambda x: x is None)


class _BoundPhase:
    """Executable paired with constant placed trailing operands (e.g., basis maps)."""

    def __init__(self, executable, extra):
        self._executable = executable
        self._extra = tuple(extra)

    def memory_analysis(self):
        return self._executable.memory_analysis()

    def as_text(self):
        return self._executable.as_text()

    def __call__(self, *args):
        return self._executable(*args, *self._extra)


class _IdentityPhase:
    """No-op finalize phase (zero compiles, zero new bytes)."""

    _local_bytes_exact = 0

    def memory_analysis(self):
        from types import SimpleNamespace
        return SimpleNamespace(
            output_size_in_bytes=0,
            temp_size_in_bytes=0,
            argument_size_in_bytes=0,
            alias_size_in_bytes=0,
            generated_code_size_in_bytes=0,
        )

    def as_text(self):
        return ""

    def __call__(self, x):
        return x


_IDENTITY_PHASE = _IdentityPhase()


def _new_bytes(executable):
    exact = getattr(executable, "_local_bytes_exact", None)
    if exact is not None:
        return int(exact)
    inner = getattr(executable, "_executable", None)
    if inner is not None:
        executable = inner
    from runtime.aot_memory import compiled_new_bytes
    return compiled_new_bytes(executable)


def _admit_finalize(mesh, carries, peak, label):
    """One pass-boundary admission before its new carries or first read exist.

    ``peak`` is the largest sequential phase above these carries: its actual
    executable increment plus the inputs/outputs held by the surrounding loop.
    Factors and other pre-existing arrays remain in the allocator's live floor.
    The store's immutable G tile is not silently resized when this is over room.
    """
    from common.gpu_utils import device_budget_bytes
    from lxkit import memory
    from runtime.aot_memory import agreed_chunk
    device_budget_bytes()
    got = -agreed_chunk(-int(_local_bytes(carries) + peak))
    price = memory.priced(got, label + " (compiled phases and retained carriers)", increment=True)
    memory.admit(label, price, memory.room(bucketed=False))
    memory.book(price)


def _zero_program(shapes, *, ahead: bool = False):
    """The admitted carry allocation, using zero-compile host tiles when small."""
    if _local_bytes(shapes) <= _ZERO_TILE_BYTES:
        return None if ahead else _LocalZeros(shapes)
    key = ('zero_program', jax.tree.structure(shapes),
           tuple((a.shape, str(a.dtype), a.sharding) for a in jax.tree.leaves(shapes)))
    if ahead:
        if key not in _kernel_cache and key not in _phase_futures:
            from common.jax_compile_cache import compile_ahead
            fn = jax.jit(
                lambda: jax.tree.map(lambda a: jnp.zeros(a.shape, a.dtype), shapes),
                out_shardings=jax.tree.map(lambda a: a.sharding, shapes))
            _phase_futures[key] = compile_ahead(fn)
        return _phase_futures.get(key)
    if key not in _kernel_cache:
        fut = _phase_futures.pop(key, None)
        if fut is not None:
            _kernel_cache[key] = fut.result()
        else:
            _kernel_cache[key] = jax.jit(
                lambda: jax.tree.map(lambda a: jnp.zeros(a.shape, a.dtype), shapes),
                out_shardings=jax.tree.map(lambda a: a.sharding, shapes)).lower().compile()
    return _kernel_cache[key]


def _shape(mesh, spec, shape):
    return jax.ShapeDtypeStruct(shape, jnp.complex128, sharding=NamedSharding(mesh, spec))


def _read_programs(st, *, single_q: bool = False):
    """The store read's executed device phases and full allocated-slot peak.

    Host placement first uploads its mu-owned tile; disk placement reads a
    slab.  Both preserve ``n_batch*b`` slots until the final packed gather.
    When ``st._read_layout == 'face'`` (used by face-factor channels so
    ``Q < P`` such as Gamma-only ``Q = 1, P = 64`` never funnels all ``P``
    ranks' rows onto rank 0), the tile stays strictly ``O(1/P)`` per rank
    through the read and lands directly at ``P(None, 'x', 'y')``.
    With ``single_q=True``, the tile holds one leading ``q`` row (used by the
    1-q ``QHostSpill`` path in :meth:`ZetaG._contract_v_face`).
    """
    slots = st.n_batch * st.b
    layout = getattr(st, '_read_layout', 'q')
    single_q = bool(single_q)
    q_eff = 1 if single_q else st.Q
    q_ax_eff = (padded_axis(1, st.P, name="ZStore single-q")
                if single_q else st.q_axis)
    q_pad_eff = int(q_ax_eff.carrier)
    x_local = False
    if layout == 'face':
        src_pfs = st._face_host_pfs if st.placement == 'host' else st._pfs
        x_local = _is_x_local_pfs(src_pfs, int(st.mesh.shape['x']), slots)
    key = ('store_read', _mesh_id(st.mesh), st.placement, layout, q_eff, q_pad_eff,
           slots, st.mu_pad, st.g_tile, x_local, single_q)
    if key not in _kernel_cache:
        pfs = jax.ShapeDtypeStruct((st.mu_pad,), jnp.int32,
                                   sharding=NamedSharding(st.mesh, P()))
        if layout == 'face':
            if st.placement == 'host':
                raw = _shape(st.mesh, P(None, _XY, None), (q_eff, slots, st.g_tile))
                move = _rows_to_face_slots(st.mesh, q_eff, slots, st.g_tile, from_disk=False)
            else:
                raw = _shape(st.mesh, P(None, None, _XY, None), (1, q_eff, slots, st.g_tile))
                move = _rows_to_face_slots(st.mesh, q_eff, slots, st.g_tile, from_disk=True)
            first, moved = _compile_phase(move, raw)
            second, tile = _compile_phase(
                _face_slots_to_packed(st.mesh, q_eff, slots, st.mu_pad, st.g_tile,
                                      x_local=x_local),
                moved, pfs)
        else:
            if st.placement == 'host':
                raw = _shape(st.mesh, P(None, _XY, None), (q_eff, slots, st.g_tile))
                move = _rows_to_q_local(st.mesh, st.P, st.n_batch, st.c, slots, q_ax_eff)
            else:
                raw = _shape(st.mesh, P(None, _XY, None, None), (1, q_pad_eff, slots, st.g_tile))
                move = _disk_tile(st.mesh, slots)
            first, moved = _compile_phase(move, raw)
            second, tile = _compile_phase(_slots_to_packed(st.mesh), moved, pfs)
        peak = max(_local_bytes(raw) + _new_bytes(first),
                   _local_bytes(raw) + _local_bytes(moved) + _local_bytes(pfs) + _new_bytes(second))
        _kernel_cache[key] = first, second, tile, peak
    return _kernel_cache[key]


def _tail_program(zeta, value, *, shell=False, q_owned=True, ahead: bool = False):
    """The actual terminal exchange/unpack, including its output allocation."""
    mesh, Q, basis = zeta.mesh, zeta.store.Q, zeta.mu_basis
    if not q_owned and (basis is None or basis.is_identity):
        return None if ahead else (None, value)
    if not q_owned:
        # Share the exact compiled executable with PackedCentroidBasis so
        # downstream unpack_operator / unpack_axis calls reuse it directly.
        from common.centroid_basis import _compiled_basis_store
        if shell:
            prog, extra = basis._axis_program(1, P(None, _XY, None), True)
        else:
            prog, extra = basis._operator_program(
                len(value.shape), P(None, 'x', 'y'), True, consume=True)
        if ahead:
            return _compile_phase(prog, value, *extra, ahead=True)
        ex, out_shape = _compile_phase(prog, value, *extra, ahead=False)
        _compiled_basis_store(prog, value, ex)
        return _BoundPhase(ex, extra), out_shape
    key = ('finalize_tail', _mesh_id(mesh), Q, id(basis), bool(shell), bool(q_owned))
    def finish(x):
        if q_owned:
            x = (_finish_shell if shell else _finish_v)(mesh, Q)(x)
        if basis is not None:
            x = (basis.unpack_axis(x, 1, spec=P(None, _XY, None)) if shell
                 else basis.unpack_operator(x, spec=P(None, 'x', 'y')))
        return x
    if key not in _kernel_cache:
        _kernel_cache[key] = jax.jit(finish)
    return _compile_phase(_kernel_cache[key], value, ahead=ahead)


def _tail_plan(zetas, V, S, *, q_owned):
    """Price retained converted outputs beside the original group carries."""
    programs, peak, held = [], 0, 0
    for z, value, shell in ([(zetas[0], v, False) for v in V]
                            + [(z, s, True) for z, s in zip(zetas, S)]):
        ex, output = _tail_program(z, value, shell=shell, q_owned=q_owned)
        if ex is not None:
            peak = max(peak, held + _new_bytes(ex))
            held += _local_bytes(output)
        programs.append(ex)
    return programs, peak


def _write_program(zeta, value, *, q_owned):
    mesh, Q, basis = zeta.mesh, zeta.store.Q, zeta.mu_basis
    if not q_owned and (basis is None or basis.is_identity):
        return _IDENTITY_PHASE, value
    if not q_owned:
        from common.centroid_basis import _compiled_basis_store
        prog, extra = basis._axis_program(1, P(None, _XY, None), True)
        ex, out_shape = _compile_phase(prog, value, *extra)
        _compiled_basis_store(prog, value, ex)
        return _BoundPhase(ex, extra), out_shape
    key = ('finalize_write', _mesh_id(mesh), Q, id(basis), bool(q_owned))
    def place(x):
        if q_owned:
            x = _to_mu_owner(mesh, Q, 'mu')(x)
        return basis.unpack_axis(x, 1, spec=P(None, _XY, None)) if basis is not None else x
    if key not in _kernel_cache:
        _kernel_cache[key] = jax.jit(place)
    return _compile_phase(_kernel_cache[key], value)


def _debug_program(zeta, *args):
    mesh, Q, basis = zeta.mesh, zeta.store.Q, zeta.mu_basis
    solver, n_log = zeta.solver_kind, zeta.n_rmu_solve
    key = ('finalize_debug', _mesh_id(mesh), Q, id(basis), solver, n_log)
    def compare(F, dense, result):
        other = _finish_v(mesh, Q)(_v_from_m(mesh, solver, n_log)(F, dense))
        if basis is not None:
            other = basis.unpack_operator(other, spec=P(None, 'x', 'y'))
        return jnp.linalg.norm(other - result) / jnp.linalg.norm(result)
    if key not in _kernel_cache:
        _kernel_cache[key] = jax.jit(compare)
    return _compile_phase(_kernel_cache[key], *args)[0]


def _single_pass_peak(tile, read_peak, step_peak, tail_peak, writer, zeta_io):
    """Read, compute, write, terminal phases with one read-ahead and writer hold."""
    write_new = written = write_call = producer = 0
    if writer is not None:
        write_new, producer = _new_bytes(writer[0]), _local_bytes(writer[1])
        written = zeta_io.retained_previous_write_inputs * producer
        write_call = zeta_io.write_device_scratch('zeta_q_G', writer[1])
    return write_call + max(read_peak + tile + written,
               tile + step_peak + tile + written,
               3 * tile + written + write_new if writer is not None else 0,
               3 * tile + written + producer if writer is not None else 0,
               tail_peak + written)


class ZStore:
    """Write-once ``Z_q(μ, G)``; the GPU holds only the batch being written.

    Tile-major: G is cut into ``n_Gt`` tiles of ``G_tile`` slots, so a batch
    write and a G-tile read are both a few large contiguous blocks (the
    owner's ``(q_tile, μ_batch, G_tile)`` chunking; SlabIO datasets are
    contiguous, so the tiling lives in the dataset shape).  One resource,
    placed by the memory planner:

    * ``'disk'``: a slab_io scratch dataset ``(n_Gt, Q, n_batch·b, G_tile)``
      in packed μ order.  A batch is one hyperslab at μ offset ``β·b``; a
      G tile is one hyperslab.
    * ``'host'``: one exact-bytes numpy block ``(n_Gt, Q, n_batch, c,
      G_tile)`` per local device: each rank keeps the rows it computed, and
      a G tile is one contiguous read.

    Rows are μ-owned (rank p owns batch slots ``p·c + [0, c)``, ``c = b/P``),
    as route G produces them.

    ponytail: the store never lives on the device (owner simplification,
    2026-09-23).  A small deck whose whole store would fit beside the batch
    (CrI3 8x8 P16: 1.1 GB/rank) pays one host round trip, ~1 s; the
    upgrade path is a device placement here, priced by the planner.

    :meth:`read_tile` returns ``Z[:, :, tile]`` q-local,
    ``(Q_pad, μ_pad, G_tile)`` at ``P(('x','y'), None, None)``; the host
    tier reaches that layout with one all-to-all per tile.
    """

    def __init__(self, *, mesh: Mesh, q_axis, mu_pad: int, g_axis, b: int,
                 placement: str, scratch_path: str | None = None,
                 packed_from_slot=None, n_batch: int | None = None):
        """``q_axis``: stored q rows (carrier a multiple of P); ``g_axis``: the
        ζ sphere cut into whole G tiles (divisor = ``G_tile``).  Both are
        ``runtime.padding.PaddedAxis`` records the kernel and the finalize share."""
        self.mesh = mesh
        self.P = _mesh_size(mesh)
        self.q_axis, self.g_axis = q_axis, g_axis
        if q_axis.divisor != self.P:
            raise ValueError(f"ZStore: {q_axis} must divide over P={self.P}")
        self.Q, self.mu_pad, self.n_G = q_axis.logical, int(mu_pad), g_axis.carrier
        self.b, self.c = int(b), int(b) // self.P
        if self.b % self.P:
            raise ValueError(f"ZStore: batch {b} must be a multiple of P={self.P} "
                             "(each rank owns b/P of its rows)")
        self.g_tile = g_axis.divisor
        self.n_Gt = g_axis.carrier // g_axis.divisor
        self.n_batch = (-(-self.mu_pad // self.b) if n_batch is None
                        else int(n_batch))
        self.Q_pad = q_axis.carrier
        self.placement = str(placement)
        # The store's μ axis is batch-slot order (β·b + j); readers gather the
        # packed carrier from it.  Contiguous batches make this a prefix.
        pfs = (np.arange(self.mu_pad, dtype=np.int32) if packed_from_slot is None
               else np.asarray(packed_from_slot, dtype=np.int32))
        if pfs.shape != (self.mu_pad,):
            raise ValueError(f"ZStore: packed_from_slot has shape {pfs.shape}")
        self._pfs = pfs
        # Rank-major source index for direct O(1/P) host->face reads without q-local funnel.
        nc = self.n_batch * self.c
        self._face_host_pfs = np.where(
            pfs >= 0,
            ((pfs // self.c) % self.P) * nc + (pfs // self.b) * self.c + (pfs % self.c),
            -1).astype(np.int32)
        self._read_layout = 'q'
        self.bytes_written = 0
        self.bytes_read = 0
        self.t_write = 0.0
        self.t_read = 0.0
        if self.placement == 'host':
            # One tile-major numpy block per addressable device, exact bytes
            # (Q·n_batch·c·N_G·16 per rank): a G tile's rows for every batch
            # are one contiguous (Q, n_batch·c, G_tile) read.  ponytail:
            # pageable, not the pinned HostTileStore -- VI3 12x12 P16 (33.4
            # GB/rank of Z) was host-OOM-killed on it (p4v_vi3_p16_whole); the
            # pinned tier returns when the planner can price its overhead.
            # np.zeros commits pages on first write, so a batch never
            # written (a truncated debug fit) costs nothing and reads zero.
            self._host = {dev.id: np.zeros(
                (self.n_Gt, self.Q, self.n_batch, self.c, self.g_tile), np.complex128)
                for dev in mesh.local_devices}
        elif self.placement == 'disk':
            from file_io.slab_io import SlabIO
            if scratch_path is None:
                raise ValueError("ZStore(disk) needs scratch_path")
            self.path = str(scratch_path)
            self._io = SlabIO(self.path, mode='w', mesh=mesh)
            self._io.create_dataset(
                'Z', shape=(self.n_Gt, self.Q, self.n_batch * self.b,
                            self.g_tile), dtype=np.complex128)
        else:
            raise ValueError(f"ZStore: unknown placement {placement!r}")

    # -- write ------------------------------------------------------------
    def write_batch(self, beta: int, rows: jax.Array, *, accumulate: bool = False) -> None:
        """``rows (Q, b, n_Gt·G_tile)`` at ``P(None, ('x','y'), None)`` for batch ``beta``.

        When ``accumulate=True`` (Tier-3 multi-pass streaming), adds ``rows``
        into the existing batch slab in place (host ``+=`` or disk
        ``sync_writes -> read_slab -> add -> write_slab``).
        """
        t0 = time.perf_counter()
        beta_i = int(beta)
        if self.placement == 'host':
            # The next batch is already dispatched, so this D2H overlaps it.
            for shard in rows.addressable_shards:
                d = np.asarray(shard.data).reshape(self.Q, self.c, self.n_Gt,
                                                   self.g_tile).transpose(2, 0, 1, 3)
                if accumulate:
                    self._host[shard.device.id][:, :, beta_i] += d
                else:
                    self._host[shard.device.id][:, :, beta_i] = d
        else:
            if accumulate:
                self._io.sync_writes()
                prev = self._io.read_slab(
                    'Z',
                    shape=(self.n_Gt, self.Q, self.b, self.g_tile),
                    offset=(0, 0, beta_i * self.b, 0),
                    mesh=self.mesh,
                    partition_spec=P(None, None, _XY, None),
                )
                tiled = _tile_rows_add(
                    self.mesh, self.Q, self.b, self.n_Gt, self.g_tile)(prev, rows)
                self.bytes_read += self.Q * self.b * self.n_Gt * self.g_tile * 16
            else:
                tiled = _tile_rows(self.mesh, self.Q, self.b, self.n_Gt, self.g_tile)(rows)
            self._io.write_slab('Z', tiled, offset=(0, 0, beta_i * self.b, 0))
            jax.block_until_ready(tiled)
        self.bytes_written += self.Q * self.b * self.n_Gt * self.g_tile * 16
        self.t_write += time.perf_counter() - t0

    def sync(self) -> None:
        """Drain this store's queued (asynchronous, collective) disk writes.

        Two stores writing at once put two SlabIO worker threads' collective
        MPI-IO on the wire together, in an order no rank agrees on; a
        multi-channel fit drains each store before the next one writes.
        """
        if self.placement == 'disk':
            self._io.sync_writes()

    # -- read -------------------------------------------------------------
    def read_tile(self, t: int, *, q_idx: int | None = None) -> jax.Array:
        """G tile ``t``, q-local or directly on the face (``self._read_layout``).

        When ``q_idx`` is provided, reads only the single ``q`` row
        ``q_idx`` (shape ``(1, mu_pad, g_tile)`` in face layout or
        ``(P, mu_pad, g_tile)`` in q-local layout).
        """
        t0 = time.perf_counter()
        t = int(t)
        single_q = q_idx is not None
        if single_q:
            q_i = int(q_idx)
            if not (0 <= q_i < self.Q):
                raise IndexError(f"ZStore.read_tile: q_idx={q_i} out of range [0, {self.Q})")
        move, pack, _tile, _peak = _read_programs(self, single_q=single_q)
        face_layout = getattr(self, '_read_layout', 'q') == 'face'
        q_count = 1 if single_q else self.Q
        if self.placement == 'disk':
            self._io.sync_writes()
            if face_layout:
                raw = self._io.read_slab(
                    'Z', shape=(1, q_count, self.n_batch * self.b, self.g_tile),
                    offset=(t, q_i if single_q else 0, 0, 0), mesh=self.mesh,
                    partition_spec=P(None, None, _XY, None))
            elif single_q:
                raw = self._io.read_slab(
                    'Z', shape=(1, self.P, self.n_batch * self.b, self.g_tile),
                    offset=(t, q_i, 0, 0),
                    valid_shape=(1, 1, self.n_batch * self.b, self.g_tile),
                    mesh=self.mesh,
                    partition_spec=P(None, _XY, None, None))
            else:
                raw = self._io.read_slab(
                    'Z', shape=(1, self.Q_pad, self.n_batch * self.b, self.g_tile),
                    offset=(t, 0, 0, 0), mesh=self.mesh,
                    partition_spec=P(None, _XY, None, None))
            out = move(raw)
        else:
            nc = self.n_batch * self.c
            if single_q:
                tiles_loc = {
                    dev: self._host[dev.id][t, q_i:q_i + 1].reshape(1, nc, self.g_tile)
                    for dev in self.mesh.local_devices
                }
            else:
                tiles_loc = {
                    dev: self._host[dev.id][t].reshape(self.Q, nc, self.g_tile)
                    for dev in self.mesh.local_devices
                }
            local = _host_tile_to_device(
                self.mesh, P(None, _XY, None), (q_count, self.P * nc, self.g_tile),
                tiles_loc)
            out = move(local)
        # Store slot order → packed centroid order (a prefix for contiguous
        # batches, a gather for orbit batches).
        from common.collectives import device_put_process_local_cached
        src_pfs = (self._face_host_pfs if (face_layout and self.placement == 'host')
                   else self._pfs)
        pfs = device_put_process_local_cached(src_pfs, NamedSharding(self.mesh, P()))
        out = pack(out, pfs)
        # Not blocked: the caller prefetches tile t+1 behind tile t's work.
        self.bytes_read += q_count * self.mu_pad * self.g_tile * 16
        self.t_read += time.perf_counter() - t0
        return out

    def close(self) -> None:
        if self.placement == 'host':
            self._host.clear()
        else:
            self._io.close()
            if jax.process_index() == 0:
                import os
                try:
                    os.unlink(self.path)
                except OSError:
                    pass

    def receipt(self) -> str:
        return (f"  Z store: placement={self.placement}, μ-owned rows, "
                f"(Q={self.Q}, μ={self.mu_pad}, "
                f"N_G={self.n_G}) as {self.n_Gt} tiles x {self.g_tile}, "
                f"{self.n_batch} batches of {self.b}; written "
                f"{self.bytes_written / 1e9:.2f} GB in {self.t_write:.2f} s, "
                f"read {self.bytes_read / 1e9:.2f} GB in {self.t_read:.2f} s "
                f"(global volumes)")


def _tile_rows(mesh, Q, b, n_Gt, g_tile):
    """``(Q, b, n_Gt·G_tile)`` μ-sharded → ``(n_Gt, Q, b, G_tile)`` μ-sharded (local)."""
    key = ('tile_rows', _mesh_id(mesh), Q, b, n_Gt, g_tile)
    fn = _kernel_cache.get(key)
    if fn is None:
        @partial(shard_map, mesh=mesh, in_specs=(P(None, _XY, None),),
                 out_specs=P(None, None, _XY, None), check_vma=False)
        def _f(r):
            q, c, _ = r.shape
            return jnp.transpose(r.reshape(q, c, n_Gt, g_tile), (2, 0, 1, 3))
        fn = jax.jit(_f)
        _kernel_cache[key] = fn
    return fn


def _tile_rows_add(mesh, Q, b, n_Gt, g_tile):
    """Add ``rows (Q, b, n_Gt·G_tile)`` into ``prev (n_Gt, Q, b, G_tile)`` in place (donated)."""
    key = ('tile_rows_add', _mesh_id(mesh), Q, b, n_Gt, g_tile)
    fn = _kernel_cache.get(key)
    if fn is None:
        @partial(shard_map, mesh=mesh,
                 in_specs=(P(None, None, _XY, None), P(None, _XY, None)),
                 out_specs=P(None, None, _XY, None), check_vma=False)
        def _f(prev, r):
            q, c, _ = r.shape
            return prev + jnp.transpose(r.reshape(q, c, n_Gt, g_tile), (2, 0, 1, 3))
        fn = jax.jit(_f, donate_argnums=(0,))
        _kernel_cache[key] = fn
    return fn


def _concat_q_mush(mesh, Q):
    """Concatenate ``Q`` single-q ``(1, mu, n)`` shell tiles at ``P(None, ('x','y'), None)``."""
    key = ('concat_q_mush', _mesh_id(mesh), int(Q))
    fn = _kernel_cache.get(key)
    if fn is None:
        sh = NamedSharding(mesh, P(None, _XY, None))

        @partial(jax.jit, out_shardings=sh)
        def _cat(xs):
            return jnp.concatenate(xs, axis=0)

        fn = _cat
        _kernel_cache[key] = fn
    return fn


def _rows_to_q_local(mesh, P_, n_batch, c, mu_pad, q_axis):
    """Rank-local rows ``(Q, P·n_batch·c, g)`` (μ in rank-major order) → q-local."""
    key = ('rows_to_q_local', _mesh_id(mesh), P_, n_batch, c, mu_pad, q_axis)
    fn = _kernel_cache.get(key)
    if fn is None:
        @partial(shard_map, mesh=mesh, in_specs=(P(None, _XY, None),),
                 out_specs=P(_XY, None, None), check_vma=False)
        def _f(x):                                        # (Q, n_batch·c, g)
            x = pad_to_axis(x, q_axis, axis=0)
            x = jax.lax.all_to_all(x, _XY, split_axis=0, concat_axis=1,
                                   tiled=True)            # (Q_pad/P, P·n_b·c, g)
            return _reorder_rank_major(x, P_, n_batch, c, mu_pad, axis=1)
        fn = jax.jit(_f)
        _kernel_cache[key] = fn
    return fn


def _disk_tile(mesh, mu_pad):
    key = ('disk_tile', _mesh_id(mesh), mu_pad)
    fn = _kernel_cache.get(key)
    if fn is None:
        @partial(shard_map, mesh=mesh, in_specs=(P(None, _XY, None, None),),
                 out_specs=P(_XY, None, None), check_vma=False)
        def _f(raw):
            return jax.lax.slice_in_dim(raw[0], 0, mu_pad, axis=1)
        fn = jax.jit(_f)
        _kernel_cache[key] = fn
    return fn


def _rows_to_face_slots(mesh, Q, slots, g_tile, *, from_disk: bool):
    """μ-sharded ``(Q, slots, g_tile)`` at ``P(None, _XY, None)`` → ``P(None, 'x', 'y')``
    in ONE ``'y'`` all-to-all (strictly ``O(1/P)`` per rank for every ``Q`` including ``Q = 1``)."""
    key = ('rows_to_face_slots', _mesh_id(mesh), int(Q), int(slots), int(g_tile), bool(from_disk))
    fn = _kernel_cache.get(key)
    if fn is None:
        py = int(mesh.shape['y'])
        in_spec = P(None, None, _XY, None) if from_disk else P(None, _XY, None)

        @partial(shard_map, mesh=mesh, in_specs=(in_spec,),
                 out_specs=P(None, 'x', 'y'), check_vma=False)
        def _f(x):
            if from_disk:
                x = x[0]                                    # (Q, slots/P, g_tile)
            if py == 1:
                return x
            return jax.lax.all_to_all(x, 'y', split_axis=2, concat_axis=1, tiled=True)
        fn = jax.jit(_f)
        _kernel_cache[key] = fn
    return fn


def _face_slots_to_packed(mesh, Q, slots, mu_pad, g_tile, *, x_local: bool = False):
    """Permute/crop ``(Q, slots, g_tile)`` → ``(Q, mu_pad, g_tile)`` on ``P(None, 'x', 'y')``.

    When ``x_local=True`` (the standard case for x-aligned host ``ZStore``
    orbit batches), every active centroid in x-shard ``rx`` already sits in
    that x-shard's local slot range, so the gather is 100% rank-local with
    zero ``'x'`` all-to-alls.  Otherwise falls back to the general ``O(1/P)``
    two-``'x'``-all-to-all permute.
    """
    x_local = bool(x_local)
    key = ('face_slots_to_packed', _mesh_id(mesh), int(Q), int(slots), int(mu_pad),
           int(g_tile), x_local)
    fn = _kernel_cache.get(key)
    if fn is None:
        px, py = int(mesh.shape['x']), int(mesh.shape['y'])
        m_y = int(g_tile) // py
        M = int(Q) * m_y
        M_pad = -(-M // px) * px
        slots_x = int(slots) // px
        mu_x = int(mu_pad) // px
        spec = P(None, 'x', 'y')

        @partial(shard_map, mesh=mesh, in_specs=(spec, P()),
                 out_specs=spec, check_vma=False)
        def _g(x, pfs):                                     # x: (Q, slots/px, g_tile/py)
            if px == 1:
                y = jnp.take(x, jnp.clip(pfs, 0, None), axis=1)
                return jnp.where((pfs >= 0)[None, :, None], y, 0)
            if x_local:
                rx = jax.lax.axis_index('x')
                loc_pfs = jax.lax.dynamic_slice_in_dim(pfs, rx * mu_x, mu_x, axis=0)
                loc_idx = loc_pfs - rx * slots_x
                y = jnp.take(x, jnp.clip(loc_idx, 0, slots_x - 1), axis=1)
                return jnp.where((loc_pfs >= 0)[None, :, None], y, 0)
            flat = jnp.moveaxis(x, 1, 0).reshape(slots_x, M)
            if M_pad > M:
                flat = jnp.pad(flat, ((0, 0), (0, M_pad - M)))
            flat = jax.lax.all_to_all(flat, 'x', split_axis=1, concat_axis=0, tiled=True)
            gathered = jnp.take(flat, jnp.clip(pfs, 0, None), axis=0)
            gathered = jnp.where((pfs >= 0)[:, None], gathered, 0)
            out = jax.lax.all_to_all(gathered, 'x', split_axis=0, concat_axis=1, tiled=True)
            if M_pad > M:
                out = out[:, :M]
            return jnp.moveaxis(out.reshape(mu_x, int(Q), m_y), 0, 1)
        fn = jax.jit(_g)
        _kernel_cache[key] = fn
    return fn


# ---------------------------------------------------------------------------
# ζ held as (Z store, C⁺): formed tile by tile, never materialized whole
# ---------------------------------------------------------------------------


def shell_positions(shell_slots, sel):
    """Positions in the kept columns ``shell_slots (Q, n)`` of the sphere
    slots ``sel (Q, j)``; a slot the pass did not keep is a refusal."""
    kept = np.asarray(shell_slots, dtype=np.int32)
    sel = np.asarray(sel, dtype=np.int32)
    pos = np.zeros_like(sel)
    for q in range(sel.shape[0]):
        for j in range(sel.shape[1]):
            hit = np.flatnonzero(kept[q] == sel[q, j])
            if hit.size == 0:
                raise ValueError(
                    "GATE zeta-mubatch-shell: got head slot "
                    f"{int(sel[q, j])} at stored q {q}, want a slot the V_q "
                    f"pass kept ({kept[q].tolist()}); why: that pass keeps "
                    "only the columns its head consumers named, so this "
                    "consumer would read a ζ column that was never formed.")
            pos[q, j] = hit[0]
    return pos


class ZetaG:
    """ζ_q(G) = C_q⁺ Z_q(G) held as its :class:`ZStore` and the C⁺ factor.

    Presents the metadata a G-flat ζ reader presents (``n_rmu``,
    ``zeta_layout``, ``gvec_components``) so the V_q and head-channel
    consumers take it in place of a ``ZetaLoader``; their data comes through
    :meth:`contract_v`, which streams G tiles once: C⁺ applied on each tile,
    ``V_q += conj(ζ) diag(v_q) ζᵀ`` accumulated, ζ kept at the columns the
    caller names (the head consumers' slots), and each ζ tile written only
    when a file is wanted.  Every rank owns whole q's (the factor's R4 batch
    layout; with ``Q < P`` some ranks own only pad rows) and the pass moves
    no data but the store read; the only resident accumulator is V
    (``⌈Q/P⌉·μ²``).
    """

    zeta_layout = 'G_flat'

    def __init__(self, store, *, mesh, L_q, lu_piv, solver_kind,
                 batched_route, n_rmu_solve, n_rmu, mu_basis,
                 ngk_per_q, gvec_components, path, print_fn=None):
        # ``print_fn`` is accepted for callers that still pass it; receipts go to ``log``.
        self.store = store
        self.mesh = mesh
        self.L_q, self.lu_piv = L_q, lu_piv
        # The hoisted transverse LU travels as (LU, pivots): the 'lu' seam.
        self.solver_kind = 'lu' if lu_piv is not None else str(solver_kind)
        if self.solver_kind in _FACE_KINDS and (store.g_tile % int(mesh.shape['y']) == 0):
            # Read tiles directly into P(None, 'x', 'y') in O(1/P) memory per rank:
            # prevents the Q < P (e.g. Gamma-only Q=1, P=64) rank-0 O(P) funnel.
            store._read_layout = 'face'
        self.batched_route = str(batched_route)
        self.n_rmu_solve = int(n_rmu_solve)
        self.n_rmu = int(n_rmu)
        self.n_rmu_disk = int(n_rmu)
        self.mu_basis = mu_basis
        self.ngk_per_q = np.asarray(ngk_per_q, dtype=np.int32)
        self.gvec_components = np.asarray(gvec_components, dtype=np.int32)
        self.ngkmax = int(self.gvec_components.shape[-1])
        self.path = str(path)
        self.shell_slots = self.shell = None
        self.receipt = ""
        # A charge file is completed by the V pass, with exactly its ζ tiles.
        # The fit owner supplies completeness/provenance after its final batch.
        self.pending_file = None
        self._precompiled_face_step_room = None

    @property
    def factor(self):
        """The factor operand of :func:`_logical_solve`: B, C⁺ or (LU, pivots)."""
        if self.L_q is None:
            raise ValueError("ZetaG: fit factor was retired after its consuming V pass")
        return self.L_q if self.lu_piv is None else (self.L_q, self.lu_piv)

    def write_file(self, zeta_io, *, print_fn=None):
        """Stream every G tile once and write ζ = C⁻¹Z into ``zeta_q_G`` (no V)."""
        Q = self.store.Q
        self.contract_v(None,
                        keep=np.zeros((Q, 1), np.int32), zeta_io=zeta_io,
                        print_fn=print_fn, with_v=False)


    # -- the one pass ---------------------------------------------------
    def contract_v(self, v_table, *, keep, zeta_io=None, print_fn=None, with_v=True,
                   consume_fit_factor: bool = False,
                   _force_1q_host_v: bool = False):
        """Stream every G tile once; return V (Q, μ_pad, μ_pad) at ``P(None,'x','y')``.

        ``v_table`` is ``(Q, ngkmax)`` v(q+G) on the stored sphere.  ``keep``
        ``(Q, n)`` names the sphere slots the head consumers read (slot 0
        first); ζ at them comes back as ``self.shell (Q, μ_pad, n)``.  V and
        the shell are in the canonical (file) centroid order.  With
        ``zeta_io`` the masked ζ tiles are also written to ``zeta_q_G``;
        ``with_v=False`` (:meth:`write_file`) forms and writes ζ only;
        ``v_table`` is unused and may be ``None``.  ``consume_fit_factor=True``
        releases ``self.L_q`` right after the G-tile loop, before unpacking V.
        """
        if self.pending_file is not None and with_v and zeta_io is None:
            return self._contract_v_and_write(
                v_table, keep=keep, print_fn=print_fn,
                consume_fit_factor=consume_fit_factor,
                _force_1q_host_v=_force_1q_host_v)
        if self.solver_kind in _FACE_KINDS:
            return self._contract_v_face(
                v_table, keep=keep, zeta_io=zeta_io, with_v=with_v,
                consume_fit_factor=consume_fit_factor,
                _force_1q_host_v=_force_1q_host_v)
        keep = np.asarray(keep, dtype=np.int32)
        if keep.ndim != 2 or keep.shape[0] != self.store.Q:
            raise ValueError(
                f"ZetaG.contract_v: keep must be (Q={self.store.Q}, n) slots; got {keep.shape}.")
        t0 = time.perf_counter()
        if with_v and zeta_io is None:
            return _contract_v_group_face([self], ((0, 0),), [v_table], keep, t0)[0]
        # Write-only (or with_v + zeta_io) path for q-local LU factors.
        st, mesh, Q = self.store, self.mesh, self.store.Q
        from common.collectives import device_put_process_local, device_put_process_local_cached
        ngk_h = np.asarray(self.ngk_per_q, dtype=np.int32)
        pad_q = int(st.q_axis.carrier) - int(ngk_h.shape[0])
        if pad_q > 0:
            ngk_h = np.pad(ngk_h, (0, pad_q))
        qngk = device_put_process_local(np.ascontiguousarray(ngk_h), NamedSharding(mesh, P(_XY)))
        rep0 = NamedSharding(mesh, P())
        t0_dev = device_put_process_local_cached(np.int32(0), rep0)
        _, _, tile_shape, read_peak = _read_programs(st)
        solve, zt_shape = _compile_phase(
            _q_lu_former(mesh, self.n_rmu_solve, st.g_tile, st.Q_pad),
            self.factor, tile_shape, qngk, t0_dev)
        writer = _write_program(self, zt_shape, q_owned=True) if zeta_io is not None else None
        peak = _single_pass_peak(_local_bytes(tile_shape), read_peak, _new_bytes(solve), 0, writer, zeta_io)
        _admit_finalize(mesh, (), peak, f"zeta q-owner write G tile {st.g_tile}")
        from common.progress import LoopProgress
        _zprog = LoopProgress(
            st.n_Gt, title="zeta G-tile write", item_name="G-tile",
            max_updates=min(st.n_Gt, 10), quiet_single=True).start()
        nxt = st.read_tile(0)
        for t in range(st.n_Gt):
            Zt = nxt
            t_dev = t0_dev if t == 0 else device_put_process_local_cached(np.int32(t), rep0)
            zt = solve(self.factor, Zt, qngk, t_dev)
            del Zt
            if zeta_io is not None:
                self._write_tile(zeta_io, zt, t * st.g_tile, program=writer[0])
                if st.placement == 'disk':
                    zeta_io.sync_writes()
            del zt
            _zprog.step()
            nxt = st.read_tile(t + 1) if t + 1 < st.n_Gt else None
        _zprog.finish()
        if not with_v:
            self.receipt = (f"  μ-batch ζ pass: {st.n_Gt} G tiles, q-local, "
                            f"{time.perf_counter() - t0:.2f}s (store read {st.t_read:.2f}s); zeta file written")
            return None
        return _contract_v_group_face([self], ((0, 0),), [v_table], keep, t0)[0]

    def _contract_v_and_write(self, v_table, *, keep, print_fn=None,
                              consume_fit_factor: bool = False,
                              _force_1q_host_v: bool = False):
        """Persist the same ζ tiles used in V, then authenticate the closed file.

        The header/dataset already exist with ``zeta_is_done=False``. A failed
        or truncated pass cannot advertise a reusable file. The existing tile
        writer drains before the rank-zero metadata update; no ζ stack is kept.
        """
        import os
        from file_io.slab_io import SlabIO
        from file_io.isdf_header import mark_zeta_done, stamp_fit_provenance
        from common.collectives import barrier, rank0_transaction
        from common.production_report import emit_file_written
        pending = self.pending_file
        t_write = time.perf_counter()
        with SlabIO(self.path, mode='a', mesh=self.mesh) as io:
            # Register this fresh handle's logical disk geometry; carrier
            # padding is clipped by SlabIO rather than enlarging the file.
            io.create_dataset('zeta_q_G', shape=(self.store.Q, self.n_rmu, self.ngkmax),
                              dtype=np.complex128)
            V = self.contract_v(
                v_table, keep=keep, zeta_io=io, print_fn=print_fn,
                consume_fit_factor=consume_fit_factor,
                _force_1q_host_v=_force_1q_host_v)
        barrier("zeta_v_writes_complete")
        def complete():
            if pending["provenance"] is not None:
                stamp_fit_provenance(self.path, pending["provenance"])
            mark_zeta_done(self.path)
        if pending["complete"]:
            rank0_transaction(self.path, stage="zeta_v_provenance", write=complete)
        emit_file_written(
            os.path.basename(self.path),
            os.path.abspath(self.path),
            elapsed_s=time.perf_counter() - t_write,
            dims=f"n_q = {self.store.Q}, n_mu = {self.n_rmu}, n_gvec = {self.ngkmax}",
        )
        self.pending_file = None
        return V

    def precompile_contract_v_ahead(self, keep_cols: int, *, with_v: bool = True,
                                    with_zeta_io: bool = False,
                                    room_hint: int | None = None):
        """Overlap face-finalize XLA compiles with ``zeta_fit.mubatch.loop`` GPU work."""
        if self.solver_kind not in _FACE_KINDS:
            return []
        st, mesh, Q = self.store, self.mesh, self.store.Q
        mu = int(st.mu_pad)
        n_keep = int(keep_cols)
        rep = NamedSharding(mesh, P())
        S = jax.ShapeDtypeStruct
        direct_face = getattr(st, '_read_layout', 'q') == 'face'
        need_zt = bool(with_zeta_io)
        carry = (_shape(mesh, P(None, 'x', 'y'), (Q, mu, mu)) if with_v else None,
                 _shape(mesh, P(None, _XY, None), (Q, mu, n_keep)))
        if direct_face:
            tile_shape = _shape(mesh, P(None, 'x', 'y'), (Q, mu, int(st.g_tile)))
        else:
            tile_shape = _shape(mesh, P(_XY, None, None), (int(st.Q_pad), mu, int(st.g_tile)))
        from common.gpu_utils import shared_device_room
        from runtime.aot_memory import agreed_chunk
        raw_room = int(shared_device_room("isdf zeta face apply"))
        if room_hint is not None:
            raw_room = min(raw_room, int(room_hint))
        is_accel = any(getattr(d, 'platform', 'cpu') != 'cpu' for d in mesh.local_devices)
        one_q_m = (mu * mu * 16) // _mesh_size(mesh)
        qm_bytes = Q * one_q_m
        resident_need = qm_bytes + one_q_m + _local_bytes(tile_shape)
        agreed_raw_room = int(agreed_chunk(raw_room))
        predict_1q_host = bool(with_v and Q > 1 and is_accel and resident_need > agreed_raw_room)
        t_abs = S((), jnp.int32, sharding=rep)
        if predict_1q_host:
            room_q_1q = _face_room(raw_room + qm_bytes)
            self._precompiled_face_step_1q_room = room_q_1q
            _, _, tile_shape_1q, _ = _read_programs(st, single_q=True)
            step_fn_1q = _face_step_kernel(
                mesh, 1, st.g_tile, True,
                inverse=(self.solver_kind == 'inverse'),
                direct_face=direct_face, need_zt=need_zt, room_hint=room_q_1q)
            B_1q_abs = _shape(mesh, P(None, 'x', 'y'), (1, mu, mu))
            v_1q_abs = S((1, int(st.g_axis.carrier)), jnp.complex128, sharding=rep)
            ngk_1q_abs = S((1,), jnp.int32, sharding=rep)
            sl_1q_abs = S((1, n_keep), jnp.int32, sharding=rep)
            carry_1q = (_shape(mesh, P(None, 'x', 'y'), (1, mu, mu)),
                        _shape(mesh, P(None, _XY, None), (1, mu, n_keep)))
            futs = [
                _compile_phase(step_fn_1q, B_1q_abs, tile_shape_1q, v_1q_abs, ngk_1q_abs,
                               sl_1q_abs, t_abs, *carry_1q, ahead=True),
                _zero_program(carry_1q, ahead=True),
                _tail_program(self, carry_1q[0], shell=False, q_owned=False, ahead=True),
                _tail_program(self, carry[1], shell=True, q_owned=False, ahead=True),
            ]
            return [f for f in futs if f is not None]
        room_q = _face_room(raw_room)
        self._precompiled_face_step_room = room_q
        step_fn = _face_step_kernel(
            mesh, Q, st.g_tile, bool(with_v),
            inverse=(self.solver_kind == 'inverse'),
            direct_face=direct_face, need_zt=need_zt, room_hint=room_q)
        v_abs = S((Q, int(st.g_axis.carrier)), jnp.complex128, sharding=rep) if with_v else None
        ngk_abs = S((Q,), jnp.int32, sharding=rep)
        sl_abs = S((Q, n_keep), jnp.int32, sharding=rep)
        futs = [
            _compile_phase(step_fn, self.factor, tile_shape, v_abs, ngk_abs, sl_abs, t_abs, *carry, ahead=True),
            _zero_program(carry, ahead=True),
        ]
        if with_v:
            futs.append(_tail_program(self, carry[0], shell=False, q_owned=False, ahead=True))
            futs.append(_tail_program(self, carry[1], shell=True, q_owned=False, ahead=True))
        return [f for f in futs if f is not None]

    def _contract_v_face(self, v_table, *, keep, zeta_io, with_v, print_fn=None,
                         consume_fit_factor: bool = False,
                         _force_1q_host_v: bool = False):
        """:meth:`contract_v` for the charge channel's face factor (:mod:`isdf.cplus`): each Z
        tile moves to the face, ζ = B(BᴴZ) is formed there, and V and the shell accumulate in
        their final layouts (V at ``P(None,'x','y')``), so no rank holds a whole (μ, μ) tile.

        On accelerators when holding both ``B`` and ``V`` on device would exceed live
        room (``2*QM + F + M > budget``), automatically runs the 1-q ``QHostSpill``
        streaming path so device HBM holds only ``1*M`` of ``B_q`` and ``1*M`` of ``V_q``
        while host RAM stays bounded at ``1*QM`` via progressive ``release_q_slice``.
        """
        from common.collectives import device_put_process_local, device_put_process_local_cached
        from common.gpu_utils import shared_device_room
        from runtime.aot_memory import agreed_chunk
        t0 = time.perf_counter()
        st, mesh, Q = self.store, self.mesh, self.store.Q
        keep = np.asarray(keep, dtype=np.int32)
        if keep.ndim != 2 or keep.shape[0] != Q:
            raise ValueError(f"ZetaG.contract_v: keep must be (Q={Q}, n) slots; got {keep.shape}.")
        rep = NamedSharding(mesh, P())
        v_np = None
        if with_v:
            v_np = np.asarray(v_table, dtype=np.complex128)
            pad_g = int(st.g_axis.carrier) - int(v_np.shape[1])
            if pad_g > 0:
                v_np = np.pad(v_np, ((0, 0), (0, pad_g)))
        t0_dev = device_put_process_local_cached(np.int32(0), rep)
        mu = int(st.mu_pad)
        n_keep = int(keep.shape[1])
        carry = (_shape(mesh, P(None, 'x', 'y'), (Q, mu, mu)) if with_v else None,
                 _shape(mesh, P(None, _XY, None), (Q, mu, n_keep)))
        direct_face = getattr(st, '_read_layout', 'q') == 'face'
        need_zt = zeta_io is not None
        live_room = int(shared_device_room("isdf zeta face apply"))
        _, _, tile_shape, read_peak = _read_programs(st)
        is_accel = any(getattr(d, 'platform', 'cpu') != 'cpu' for d in mesh.local_devices)
        one_q_m = (mu * mu * 16) // _mesh_size(mesh)
        qm_bytes = Q * one_q_m
        agreed_live_room = int(agreed_chunk(live_room))
        resident_need = qm_bytes + one_q_m + _local_bytes(tile_shape)
        use_1q_host_v = (
            bool(with_v)
            and Q > 1
            and (
                bool(_force_1q_host_v)
                or (is_accel and bool(consume_fit_factor) and resident_need > agreed_live_room)
            )
        )
        if use_1q_host_v:
            return self._contract_v_face_1q_host(
                v_np=v_np, keep=keep, zeta_io=zeta_io,
                consume_fit_factor=consume_fit_factor,
                carry=carry, direct_face=direct_face,
                need_zt=need_zt, t0=t0,
                qm_bytes=qm_bytes, resident_need=resident_need,
                agreed_live_room=agreed_live_room)

        v = device_put_process_local(np.ascontiguousarray(v_np), rep) if with_v else None
        ngk = device_put_process_local_cached(np.ascontiguousarray(self.ngk_per_q, dtype=np.int32), rep)
        sl = device_put_process_local_cached(np.ascontiguousarray(keep, dtype=np.int32), rep)
        pre_room = getattr(self, '_precompiled_face_step_room', None)
        step_room = pre_room if (pre_room is not None and live_room >= pre_room) else live_room
        step_fn = _face_step_kernel(
            mesh, Q, st.g_tile, bool(with_v),
            inverse=(self.solver_kind == 'inverse'),
            direct_face=direct_face, need_zt=need_zt, room_hint=step_room)
        # Launch fused step and tail compiles concurrently on helper threads while
        # compiling zeros synchronously on the main thread.
        _compile_phase(step_fn, self.factor, tile_shape, v, ngk, sl, t0_dev, *carry, ahead=True)
        if with_v:
            _tail_program(self, carry[0], shell=False, q_owned=False, ahead=True)
            _tail_program(self, carry[1], shell=True, q_owned=False, ahead=True)
        zeros = _zero_program(carry)
        e_step, outputs = _compile_phase(step_fn, self.factor, tile_shape, v, ngk, sl, t0_dev, *carry)
        step = _new_bytes(e_step)
        tail, tail_peak = _tail_plan([self], [carry[0]] if with_v else [],
                                      [carry[1]] if with_v else [], q_owned=False)
        writer = _write_program(self, outputs[2], q_owned=False) if need_zt else None
        peak = _single_pass_peak(_local_bytes(tile_shape), read_peak, step, tail_peak, writer, zeta_io)
        _admit_finalize(mesh, carry, max(peak, _new_bytes(zeros) - _local_bytes(carry)),
                        f"zeta face finalize G tile {st.g_tile}")
        from common.progress import LoopProgress
        _v_title = ("Coulomb matrix elements <zeta|V_q|zeta>" if with_v else "zeta G-tile write")
        _vprog = LoopProgress(
            st.n_Gt, title=_v_title, item_name="G-tile",
            max_updates=min(st.n_Gt, 10)).start()
        V, S = zeros()
        nxt = st.read_tile(0)
        for t in range(st.n_Gt):
            Zt = nxt
            t_dev = t0_dev if t == 0 else device_put_process_local_cached(np.int32(t), rep)
            res = e_step(self.factor, Zt, v, ngk, sl, t_dev, V, S)
            del Zt
            if need_zt:
                V, S, zt = res
                self._write_tile(zeta_io, zt, t * st.g_tile, program=writer[0])
                if st.placement == 'disk':
                    zeta_io.sync_writes()
                del zt
            else:
                V, S = res
            del res
            _vprog.step()
            # Dispatch e_step(t) + async write_slab(t) before staging tile t+1
            # so tile t's D2H/H5Dwrite enters the collective lane ahead of t+1's
            # H2D transfer and overlaps with host->device staging of tile t+1.
            nxt = st.read_tile(t + 1) if t + 1 < st.n_Gt else None
        _vprog.finish()
        where = f"{st.n_Gt} G tiles, on the face, {time.perf_counter() - t0:.2f}s (store read {st.t_read:.2f}s)"
        if consume_fit_factor:
            # Retire B before tail[0](V) unpacks V so B and unpacked V never coexist.
            jax.block_until_ready((V, S) if with_v else S)
            self.release_fit_factor()
        if not with_v:
            self.receipt = f"  μ-batch ζ pass: {where}; zeta file written"
            return None
        V = tail[0](V) if tail[0] is not None else V
        S = tail[1](S) if tail[1] is not None else S
        self.shell, self.shell_slots = S, keep
        peak = (jax.local_devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0)
        self.receipt = (f"  μ-batch V_q: {where}; zeta file {'written' if zeta_io is not None else 'not written'}; "
                        f"device peak so far {peak / 1e9:.2f} GB")
        log.debug(self.receipt, extra=record("isdf.mubatch_v", text=self.receipt.strip()))
        return V

    def _contract_v_face_1q_host(
        self, *, v_np, keep, zeta_io, consume_fit_factor: bool,
        carry, direct_face: bool, need_zt: bool, t0: float,
        qm_bytes: int, resident_need: int, agreed_live_room: int,
    ):
        """1-q ``QHostSpill`` face finalize: keeps ``B`` and ``V`` from coexisting on GPU."""
        from common.collectives import (
            allocate_q_host_spill,
            device_put_process_local,
            device_put_process_local_cached,
            release_q_slice,
            restore_q_host_spill,
            slice_host_spill,
            spill_to_q_host,
            write_q_host_slice,
        )
        from common.gpu_utils import shared_device_room
        from common.progress import LoopProgress

        st, mesh, Q = self.store, self.mesh, self.store.Q
        mu = int(st.mu_pad)
        n_keep = int(keep.shape[1])
        rep = NamedSharding(mesh, P())
        face_sh = NamedSharding(mesh, P(None, 'x', 'y'))
        t0_dev = device_put_process_local_cached(np.int32(0), rep)
        log.info(
            f"  [ISDF 1-q V_q] spilling fit factor ({qm_bytes / 1e9:.2f} GB/rank) to "
            f"QHostSpill for Q={Q} 1-q passes (resident need {resident_need / 1e9:.2f} GB "
            f"> room {agreed_live_room / 1e9:.2f} GB)"
        )
        B_host = spill_to_q_host(self.factor, delete=bool(consume_fit_factor))
        if consume_fit_factor:
            self.release_fit_factor()

        live_room_1q = int(shared_device_room("isdf zeta face apply 1q"))
        pre_room_1q = getattr(self, '_precompiled_face_step_1q_room', None)
        step_room_1q = (pre_room_1q if (pre_room_1q is not None and live_room_1q >= pre_room_1q)
                        else live_room_1q)
        step_fn_1q = _face_step_kernel(
            mesh, 1, st.g_tile, True,
            inverse=(self.solver_kind == 'inverse'),
            direct_face=direct_face, need_zt=need_zt, room_hint=step_room_1q)
        _, _, tile_shape_1q, read_peak_1q = _read_programs(st, single_q=True)
        S_sds = jax.ShapeDtypeStruct
        B_1q_abs = _shape(mesh, P(None, 'x', 'y'), (1, mu, mu))
        v_1q_abs = S_sds((1, int(st.g_axis.carrier)), jnp.complex128, sharding=rep)
        ngk_1q_abs = S_sds((1,), jnp.int32, sharding=rep)
        sl_1q_abs = S_sds((1, n_keep), jnp.int32, sharding=rep)
        carry_1q = (_shape(mesh, P(None, 'x', 'y'), (1, mu, mu)),
                    _shape(mesh, P(None, _XY, None), (1, mu, n_keep)))
        zeros_1q = _zero_program(carry_1q)
        e_step_1q, outputs_1q = _compile_phase(
            step_fn_1q, B_1q_abs, tile_shape_1q, v_1q_abs, ngk_1q_abs, sl_1q_abs,
            t0_dev, *carry_1q)
        # Unpack non-identity PackedCentroidBasis per-q inside the loop (1*M temp)
        # instead of running full-Q unpack_operator after restore (~2.82*QM GPU spike).
        tail_1q_v, v_1q_out = _tail_program(self, carry_1q[0], shell=False, q_owned=False)
        tail_1q_peak = _new_bytes(tail_1q_v) if tail_1q_v is not None else 0
        v_canon_shape = (Q, int(v_1q_out.shape[1]), int(v_1q_out.shape[2]))
        V_host = allocate_q_host_spill(v_canon_shape, jnp.complex128, face_sh)
        writer_1q = _write_program(self, outputs_1q[2], q_owned=False) if need_zt else None
        peak_1q = _single_pass_peak(
            _local_bytes(tile_shape_1q), read_peak_1q, _new_bytes(e_step_1q),
            tail_1q_peak, writer_1q, zeta_io)
        _admit_finalize(
            mesh, carry_1q, max(peak_1q, _new_bytes(zeros_1q) - _local_bytes(carry_1q)),
            f"zeta face 1-q host finalize G tile {st.g_tile}")

        _vprog = LoopProgress(
            Q * st.n_Gt, title="Coulomb matrix elements <zeta|V_q|zeta> (1-q host-staged)",
            item_name="q-G-tile", max_updates=min(Q * st.n_Gt, 10)).start()
        S_rows = []
        try:
            for q in range(Q):
                B_q = slice_host_spill(B_host, q, q + 1)
                v_q = device_put_process_local(np.ascontiguousarray(v_np[q:q + 1]), rep)
                ngk_q = device_put_process_local_cached(
                    np.ascontiguousarray(self.ngk_per_q[q:q + 1], dtype=np.int32), rep)
                sl_q = device_put_process_local_cached(
                    np.ascontiguousarray(keep[q:q + 1], dtype=np.int32), rep)
                V_q, S_q = zeros_1q()
                nxt = st.read_tile(0, q_idx=q)
                for t in range(st.n_Gt):
                    Zt_q = nxt
                    t_dev = t0_dev if t == 0 else device_put_process_local_cached(np.int32(t), rep)
                    res = e_step_1q(B_q, Zt_q, v_q, ngk_q, sl_q, t_dev, V_q, S_q)
                    del Zt_q
                    if need_zt:
                        V_q, S_q, zt_q = res
                        self._write_tile(
                            zeta_io, zt_q, t * st.g_tile,
                            program=writer_1q[0], q_offset=q)
                        if st.placement == 'disk':
                            zeta_io.sync_writes()
                        del zt_q
                    else:
                        V_q, S_q = res
                    del res
                    _vprog.step()
                    nxt = st.read_tile(t + 1, q_idx=q) if t + 1 < st.n_Gt else None
                jax.block_until_ready((V_q, S_q))
                B_q.delete()
                del B_q, v_q
                release_q_slice(B_host, q, q + 1)
                if tail_1q_v is not None:
                    V_q = tail_1q_v(V_q)
                    jax.block_until_ready(V_q)
                write_q_host_slice(V_host, q, V_q, delete=True)
                del V_q
                S_rows.append(S_q)
            _vprog.finish()
            V = restore_q_host_spill(V_host, consume=True)
        except BaseException:
            release_q_slice(B_host, 0, Q)
            release_q_slice(V_host, 0, Q)
            raise

        S = _concat_q_mush(mesh, Q)(tuple(S_rows))
        del S_rows
        tail_s, _ = _tail_program(self, carry[1], shell=True, q_owned=False)
        S = tail_s(S) if tail_s is not None else S
        self.shell, self.shell_slots = S, keep
        where = (f"{st.n_Gt} G tiles x {Q} 1-q host-staged passes, on the face, "
                 f"{time.perf_counter() - t0:.2f}s (store read {st.t_read:.2f}s)")
        peak = (jax.local_devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0)
        self.receipt = (f"  μ-batch V_q: {where}; zeta file {'written' if zeta_io is not None else 'not written'}; "
                        f"device peak so far {peak / 1e9:.2f} GB")
        log.debug(self.receipt, extra=record("isdf.mubatch_v", text=self.receipt.strip()))
        return V

    def _write_tile(self, zeta_io, zt, g0, *, program=None, q_offset: int = 0):
        """One masked ζ tile into ``zeta_q_G`` (canonical μ order, clipped)."""
        if program is not None:
            zt = program(zt)
        else:
            zt = _to_mu_owner(self.mesh, self.store.Q, 'mu')(zt)
            if self.mu_basis is not None:
                zt = self.mu_basis.unpack_axis(zt, 1)
        zeta_io.write_slab('zeta_q_G', zt, offset=(int(q_offset), 0, int(g0)))

    def head_columns(self, sel):
        """Positions in :attr:`shell` of the stored-sphere slots ``sel (Q, j)``."""
        return shell_positions(self.shell_slots, sel)

    def release_fit_factor(self):
        """Retire this owner's factor after its last contraction, retaining head columns.

        The consuming driver calls this only after all G tiles and requested
        writes have completed. Other owners' references remain valid; no array
        is deleted. Generic ``contract_v``/``write_file`` calls remain reusable
        until that explicit retirement.
        """
        self.L_q = self.lu_piv = None

    def close(self):
        self.store.close()
        self.release_fit_factor()
        self.shell = None


def _logical_solve(solver_kind: str, n_log: int):
    """ζ_q = C_q⁻¹ Z_q at the logical μ extent for q-owner LU channels."""
    from isdf.core import _lu_apply_logical_solver
    if solver_kind != 'lu':
        raise ValueError(f"the q-owner ζ kernels run the current channels' LU; the charge "
                         f"channel's {solver_kind!r} runs on the face (ZetaG._contract_v_face)")
    lu_apply = _lu_apply_logical_solver(int(n_log))
    return lambda F, Z: lu_apply(F[0], F[1], Z)


def _factor_specs(solver_kind: str):
    """In-specs of the factor operand: whole q tiles on their owners."""
    tile = P(_XY, None, None)
    return (tile, P(_XY, None)) if solver_kind == 'lu' else tile


#: Accumulator layout: q-local blocks on their owners.
_ACC_SPEC = P(_XY, None, None)

#: Factor kinds whose ζ is formed on the face: the charge channel's B (ζ = B(BᴴZ)) and a
#: current channel's mesh inverse (ζ = C⁻¹Z, isdf.core.transverse_factor_layout).
_FACE_KINDS = ('rank_truncate', 'inverse')


def _face_coulomb_gram(mesh, left, weights, right, acc=None, *, budget_bytes=None):
    """``acc + conj(left) diag(weights) right.T`` through the bounded face GEMM owner.

    With ``acc`` (the V accumulator, donated by the caller's program) the GEMM adds
    into it (``C = acc, beta = 1``), so no (Q, mu, mu) product is formed beside V.
    Forming the product and adding it afterwards held a second face-sized block per
    G tile: on the 192-atom MoS2 cell (39,680 centroids, 5 q, 16 A100) that step's
    temporary was 16.7 GB per card and the V(q) accumulation ran out of memory.
    """
    from distrib_la import matmul
    a = jnp.conj(left) * weights[:, None, :]
    if acc is None:
        return matmul(a, right, transb="T", mesh=mesh, batched_route="auto",
                      budget_bytes=budget_bytes)
    # Keep face-resident V stationary on square meshes (never batch_reshard whole V).
    eff_budget = None if int(mesh.shape['x']) == int(mesh.shape['y']) else budget_bytes
    return matmul(a, right, acc, beta=1.0, transb="T", mesh=mesh, batched_route="auto",
                  budget_bytes=eff_budget)


def _face_room(room_hint: int | None = None) -> int:
    """Quantize multi-GiB room budgets to the largest power-of-2 <= raw so transient
    allocations between precompile_contract_v_ahead and _contract_v_face never miss cache."""
    from common.gpu_utils import shared_device_room
    raw = int(shared_device_room("isdf zeta face apply") if room_hint is None else room_hint)
    if raw < (1 << 28):
        return raw
    return 1 << (raw.bit_length() - 1)


def _face_acc_body(mesh, g_tile, with_v, zeta, v, ngk, sl, t, V, S, *,
                   need_zt: bool = True, room: int | None = None):
    """Mask ζ by ngk, accumulate V = conj(ζ) v ζᵀ on the face and shell on μ owners."""
    face = NamedSharding(mesh, P(None, 'x', 'y'))
    mush = NamedSharding(mesh, P(None, _XY, None))
    g_idx = t * g_tile + jnp.arange(zeta.shape[-1], dtype=jnp.int32)
    mask = g_idx[None, :] < ngk[:, None]
    zeta = jnp.where(mask[:, None, :], zeta, 0)
    if with_v:
        vt = jnp.where(mask, jnp.take(v, jnp.clip(g_idx, 0, v.shape[-1] - 1), axis=1), 0)
        V = jax.lax.with_sharding_constraint(
            _face_coulomb_gram(mesh, zeta, vt, zeta, acc=V, budget_bytes=room), face)
    hit = (sl[:, None, :] == g_idx[None, :, None]).astype(zeta.dtype)
    S = jax.lax.with_sharding_constraint(S + jnp.einsum('qmg,qgs->qms', zeta, hit), mush)
    return (V, S, jax.lax.with_sharding_constraint(zeta, mush)) if need_zt else (V, S)


def _b_bh(mesh, B, Z):
    """``B (B^H Z)`` on the face with ``B`` stationary: only the thin (mu, g) operands move.

    ``B`` and ``Z`` at ``P(None, 'x', 'y')``; rank (x, y) holds ``B[m in x, n in y]`` and
    ``Z[k in x, g in y]``.  With ``Y = Z^H B`` (so ``B^H Z = Y^H``):

    1. all-gather Z over 'y' (every g of the rank's k block);
    2. ``Y[:, n in y] = sum over x of conj(Z[k in x, :])^T B[k in x, n in y]`` (local GEMM, psum 'x');
    3. ``zeta[m in x, :] = sum over y of B[m in x, n in y] conj(Y[:, n in y])^T`` (local GEMM),
       reduce-scattered over 'y' onto the g face.

    The panel GEMMs this replaces sliced B inside their K loop, so XLA re-laid B's whole
    (Q, mu/p, mu/p) block once per GEMM in every G-tile step (and moved it across the grid
    diagonal for B^H): on the 192-atom MoS2 cell (39,680 centroids, 5 q, 4x4 A100) those
    copies set the step's 16.7 GB temporary.  Here the largest buffer per rank is
    (Q, mu/p, g); flops are unchanged; the moved bytes are two thin collectives per tile.
    """
    from jax import shard_map

    def local(b, z):
        zx = jax.lax.all_gather(z, 'y', axis=2, tiled=True)                 # (Q, mu/p, g)
        y = jnp.einsum('qkg,qkn->qgn', jnp.conj(zx), b)                      # (Q, g, mu/p)
        y = jax.lax.psum(y, 'x')
        out = jnp.einsum('qmn,qgn->qmg', b, jnp.conj(y))                     # (Q, mu/p, g)
        return jax.lax.psum_scatter(out, 'y', scatter_dimension=2, tiled=True)

    face = P(None, 'x', 'y')
    return shard_map(local, mesh=mesh, in_specs=(face, face), out_specs=face,
                     check_vma=False)(B, Z)


def _f_apply(mesh, F, Z):
    """``F Z`` on the face with ``F`` stationary: only the thin (mu, g) operand moves."""
    from jax import shard_map
    from common.collectives import to_transpose_partner
    p = int(mesh.shape['x'])

    def local(f, z):
        zx = jax.lax.all_gather(z, 'y', axis=2, tiled=True)                 # (Q, mu/p, g)
        zy = to_transpose_partner(zx, p)                                    # (Q, mu/p, g), k in y
        out = jnp.einsum('qmk,qkg->qmg', f, zy)                             # (Q, mu/p, g)
        return jax.lax.psum_scatter(out, 'y', scatter_dimension=2, tiled=True)

    face = P(None, 'x', 'y')
    return shard_map(local, mesh=mesh, in_specs=(face, face), out_specs=face,
                     check_vma=False)(F, Z)


def _face_kernels(mesh, Q, g_tile, with_v, inverse=False):
    """Face-channel per-tile ``(to_face, apply, acc)`` programs."""
    room = _face_room()
    key = ('face', _mesh_id(mesh), int(Q), int(g_tile), bool(with_v), room, bool(inverse))
    hit = _kernel_cache.get(key)
    if hit is not None:
        return hit
    face = NamedSharding(mesh, P(None, 'x', 'y'))
    to_face = _to_mu_owner(mesh, Q, 'xy')
    from distrib_la import cuda_lhs_jit, matmul
    square = int(mesh.shape['x']) == int(mesh.shape['y'])
    gemm = partial(matmul, mesh=mesh, batched_route="auto", budget_bytes=room)
    inv_apply = (lambda F, Z: _f_apply(mesh, F, Z)) if square else (lambda F, Z: gemm(F, Z))
    apply = cuda_lhs_jit(mesh, inv_apply if inverse else
                         (lambda B, Z: _b_bh(mesh, B, Z)), out_shardings=face)
    acc = cuda_lhs_jit(
        mesh, lambda zeta, v, ngk, sl, t, V, S: _face_acc_body(
            mesh, g_tile, with_v, zeta, v, ngk, sl, t, V, S, need_zt=True, room=room),
        donate_argnums=(5, 6))
    fn = (to_face, apply, acc)
    _kernel_cache[key] = fn
    return fn


def _face_step_kernel(mesh, Q, g_tile, with_v, *, inverse=False,
                      direct_face=False, need_zt=False, room_hint: int | None = None):
    """Fused single-program face finalize step: optional ``to_face`` + ``apply`` + ``acc``."""
    from distrib_la import cuda_lhs_jit, matmul
    room = _face_room(room_hint)
    key = ('face_step', _mesh_id(mesh), int(Q), int(g_tile), bool(with_v),
           room, bool(inverse), bool(direct_face), bool(need_zt))
    hit = _kernel_cache.get(key)
    if hit is not None:
        return hit
    face = NamedSharding(mesh, P(None, 'x', 'y'))
    mush = NamedSharding(mesh, P(None, _XY, None))
    to_face = None if direct_face else _to_mu_owner(mesh, Q, 'xy')
    square = int(mesh.shape['x']) == int(mesh.shape['y'])
    gemm = partial(matmul, mesh=mesh, batched_route="auto", budget_bytes=room)
    n_q = int(Q)

    def _one_q(F_q, Z_q, v_q, ngk_q, sl_q, t, V_q, S_q):
        if inverse:
            zeta_q = _f_apply(mesh, F_q, Z_q) if square else gemm(F_q, Z_q)
        else:
            zeta_q = _b_bh(mesh, F_q, Z_q)
        zeta_q = jax.lax.with_sharding_constraint(zeta_q, face)
        return _face_acc_body(
            mesh, g_tile, with_v, zeta_q, v_q, ngk_q, sl_q, t, V_q, S_q,
            need_zt=need_zt, room=room)

    def step(F, Z_in, v, ngk, sl, t, V, S):
        Z_face = Z_in if to_face is None else to_face(Z_in)
        if n_q <= 1:
            return _one_q(F, Z_face, v, ngk, sl, t, V, S)

        def scan_body(carry, q):
            V_c, S_c = carry
            F_q = jax.lax.dynamic_slice_in_dim(F, q, 1, axis=0)
            Z_q = jax.lax.dynamic_slice_in_dim(Z_face, q, 1, axis=0)
            v_q = jax.lax.dynamic_slice_in_dim(v, q, 1, axis=0) if with_v else None
            ngk_q = jax.lax.dynamic_slice_in_dim(ngk, q, 1, axis=0)
            sl_q = jax.lax.dynamic_slice_in_dim(sl, q, 1, axis=0)
            V_q = jax.lax.dynamic_slice_in_dim(V_c, q, 1, axis=0) if with_v else None
            S_q = jax.lax.dynamic_slice_in_dim(S_c, q, 1, axis=0)
            res_q = _one_q(F_q, Z_q, v_q, ngk_q, sl_q, t, V_q, S_q)
            if need_zt:
                V_q_new, S_q_new, zt_q = res_q
                zt_out = zt_q[0]
            else:
                V_q_new, S_q_new = res_q
                zt_out = None
            if with_v:
                V_c = jax.lax.with_sharding_constraint(
                    jax.lax.dynamic_update_slice_in_dim(V_c, V_q_new, q, axis=0), face)
            S_c = jax.lax.with_sharding_constraint(
                jax.lax.dynamic_update_slice_in_dim(S_c, S_q_new, q, axis=0), mush)
            return (V_c, S_c), zt_out

        (V_out, S_out), zt_stack = jax.lax.scan(
            scan_body, (V, S), jnp.arange(n_q, dtype=jnp.int32), unroll=1)
        if need_zt:
            return V_out, S_out, jax.lax.with_sharding_constraint(zt_stack, mush)
        return V_out, S_out

    fn = cuda_lhs_jit(mesh, step, donate_argnums=(6, 7))
    _kernel_cache[key] = fn
    return fn


def contract_v_group(zetas, pairs, v_tables, *, keep, print_fn=None):
    """Several V tiles over several ζ's in ONE pass over the G tiles."""
    t0 = time.perf_counter()
    z0 = zetas[0]
    st0 = z0.store
    for z in zetas[1:]:
        st = z.store
        if (st.Q, st.mu_pad, st.g_tile, st.n_Gt) != (st0.Q, st0.mu_pad, st0.g_tile, st0.n_Gt) \
                or z.mu_basis is not z0.mu_basis:
            raise ValueError(
                "contract_v_group: every ζ must share one store geometry "
                "and centroid basis (one fit's channels).")
    keep = np.asarray(keep, dtype=np.int32)
    if keep.ndim != 2 or keep.shape[0] != st0.Q:
        raise ValueError(
            f"contract_v_group: keep must be (Q={st0.Q}, n) slots; got {keep.shape}.")
    return _contract_v_group_face(zetas, pairs, v_tables, keep, t0)


def _q_lu_former(mesh, n_log, g_tile, Q_pad):
    """q-owner LU back-solve returning the ngk-masked rectangular ζ tile."""
    key = ('q_lu_form', _mesh_id(mesh), int(n_log), int(g_tile), int(Q_pad))
    if key not in _kernel_cache:
        one = _logical_solve('lu', n_log)
        z_spec = P(_XY, None, None)

        @partial(shard_map, mesh=mesh,
                 in_specs=(_factor_specs('lu'), z_spec, P(_XY), P()),
                 out_specs=z_spec, check_vma=False)
        def form(F, Z, ngk, t):
            g_idx = t * g_tile + jnp.arange(Z.shape[-1], dtype=jnp.int32)
            mask = g_idx[None, :] < ngk[:, None]
            return jnp.where(mask[:, None, :], jax.vmap(one)(F, Z), 0)

        _kernel_cache[key] = jax.jit(form)
    return _kernel_cache[key]


def _contract_v_group_face(zetas, pairs, v_tables, keep, t0):
    """Every grouped V and shell stays on faces, independently of factor layout.

    LU retains its original q-owner solve and exchanges only the rectangular ζ
    tile. Face factors keep their face solve. This also admits mixed families
    selected independently while earlier factors remain resident.
    """
    z0, st0 = zetas[0], zetas[0].store
    mesh, Q, mu = z0.mesh, st0.Q, int(st0.mu_pad)
    pairs = tuple((int(a), int(b)) for a, b in pairs)
    from common.collectives import device_put_process_local, device_put_process_local_cached
    rep = NamedSharding(mesh, P())
    v_padded = []
    for tbl in v_tables:
        arr = np.asarray(tbl, dtype=np.complex128)
        pad_g = int(st0.g_axis.carrier) - int(arr.shape[1])
        if pad_g > 0:
            arr = np.pad(arr, ((0, 0), (0, pad_g)))
        v_padded.append(arr)
    v = device_put_process_local(np.ascontiguousarray(np.stack(v_padded)), rep)
    ngk = device_put_process_local_cached(np.ascontiguousarray(z0.ngk_per_q, dtype=np.int32), rep)
    sl = device_put_process_local_cached(np.ascontiguousarray(keep, dtype=np.int32), rep)
    t0_dev = device_put_process_local_cached(np.int32(0), rep)
    step = _face_pair_kernel(mesh, int(st0.g_tile), pairs, len(zetas))
    V_shape = tuple(_shape(mesh, P(None, 'x', 'y'), (Q, mu, mu)) for _ in pairs)
    S_shape = tuple(_shape(mesh, P(None, _XY, None), (Q, mu, int(sl.shape[1]))) for _ in zetas)
    carries = V_shape, S_shape
    zeros = _zero_program(carries)
    ngk_q = np.asarray(z0.ngk_per_q, dtype=np.int32)
    pad_q = int(st0.q_axis.carrier) - int(ngk_q.shape[0])
    if pad_q > 0:
        ngk_q = np.pad(ngk_q, (0, pad_q))
    qngk = device_put_process_local(np.ascontiguousarray(ngk_q), NamedSharding(mesh, P(_XY)))
    programs, formed, peak, held = [], [], 0, 0
    for z in zetas:
        _, _, tile, read_peak = _read_programs(z.store)
        if z.solver_kind == 'lu':
            solve, value = _compile_phase(_q_lu_former(
                mesh, z.n_rmu_solve, st0.g_tile, st0.Q_pad), z.factor, tile, qngk, t0_dev)
            move, applied = _compile_phase(_to_mu_owner(mesh, Q, 'xy'), value)
            chain = max(_new_bytes(solve), _local_bytes(value) + _new_bytes(move))
        elif z.solver_kind in _FACE_KINDS:
            to_face, apply = _face_kernels(
                mesh, Q, st0.g_tile, False, inverse=z.solver_kind == 'inverse')[:2]
            if getattr(z.store, '_read_layout', 'q') == 'face':
                move = None
                solve, applied = _compile_phase(apply, z.factor, tile)
                chain = _new_bytes(solve)
            else:
                move, value = _compile_phase(to_face, tile)
                solve, applied = _compile_phase(apply, z.factor, value)
                chain = max(_new_bytes(move), _local_bytes(value) + _new_bytes(solve))
        else:
            raise ValueError(f"unknown grouped zeta factor {z.solver_kind!r}")
        peak = max(peak, held + read_peak, held + _local_bytes(tile) + chain)
        programs.append((move, solve))
        formed.append(applied)
        held += _local_bytes(applied)
    step, _ = _compile_phase(step, tuple(formed), v, ngk, sl, t0_dev, *carries)
    tails, tail_peak = _tail_plan(zetas, V_shape, S_shape, q_owned=False)
    peak = max(peak, held + _new_bytes(step), tail_peak, _new_bytes(zeros) - _local_bytes(carries))
    _admit_finalize(mesh, carries, peak,
                    f"zeta grouped face finalize ({len(zetas)} channels, {len(pairs)} V tiles)")
    from common.progress import LoopProgress
    _gprog = LoopProgress(
        st0.n_Gt, title="Coulomb matrix elements <zeta|V_q|zeta>", item_name="G-tile",
        max_updates=min(st0.n_Gt, 10)).start()
    V, S = zeros()
    for t in range(st0.n_Gt):
        t_dev = t0_dev if t == 0 else device_put_process_local_cached(np.int32(t), rep)
        zt = []
        for z, (move, solve) in zip(zetas, programs):
            Z = z.store.read_tile(t)
            zt.append(move(solve(z.factor, Z, qngk, t_dev)) if z.solver_kind == 'lu'
                      else solve(z.factor, Z if move is None else move(Z)))
            del Z
        zt = tuple(zt)
        V, S = step(zt, v, ngk, sl, t_dev, V, S)
        del zt
        _gprog.step()
    _gprog.finish()
    out = [ex(Vp) if ex is not None else Vp for ex, Vp in zip(tails, V)]
    for z, ex, Sa in zip(zetas, tails[len(V):], S):
        z.shell = ex(Sa) if ex is not None else Sa
        z.shell_slots = keep
    receipt = (f"  μ-batch V_q group: {len(zetas)} ζ, {len(pairs)} tiles, {st0.n_Gt} G tiles, "
               f"on the face, {time.perf_counter() - t0:.2f}s; no ζ file")
    log.debug(receipt, extra=record("isdf.mubatch_v_group", text=receipt.strip()))
    return out


def _face_pair_kernel(mesh, g_tile, pairs, n_z, *, room_hint: int | None = None):
    """One G tile of several face ζ's: ``V^{ab} += conj(ζ^a) v^{ab} ζ^bᵀ`` per pair at
    ``P(None,'x','y')`` and each ζ's shell at ``P(None,('x','y'),None)``,
    the same equations as :func:`_face_kernels`' accumulation."""
    room = _face_room(room_hint)
    key = ('face_pair', _mesh_id(mesh), int(g_tile), pairs, int(n_z), room)
    fn = _kernel_cache.get(key)
    if fn is not None:
        return fn
    face, mush = NamedSharding(mesh, P(None, 'x', 'y')), NamedSharding(mesh, P(None, _XY, None))

    def acc(Z, v, ngk, sl, t, V, S):
        g_idx = t * g_tile + jnp.arange(Z[0].shape[-1], dtype=jnp.int32)
        mask = g_idx[None, :] < ngk[:, None]                                   # (q, g)
        Z = tuple(jnp.where(mask[:, None, :], z, 0) for z in Z)
        cols = jnp.clip(g_idx, 0, v.shape[-1] - 1)
        V = tuple(jax.lax.with_sharding_constraint(_face_coulomb_gram(
            mesh, Z[a], jnp.where(mask, jnp.take(v[i], cols, axis=1), 0), Z[b],
            acc=V[i], budget_bytes=room),
            face) for i, (a, b) in enumerate(pairs))
        hit = (sl[:, None, :] == g_idx[None, :, None]).astype(Z[0].dtype)
        S = tuple(jax.lax.with_sharding_constraint(S[a] + jnp.einsum('qmg,qgs->qms', Z[a], hit), mush)
                  for a in range(n_z))
        return V, S
    from distrib_la import cuda_lhs_jit
    fn = cuda_lhs_jit(mesh, acc, donate_argnums=(5, 6))
    _kernel_cache[key] = fn
    return fn


def _to_mu_owner(mesh, Q, split):
    """q-local ``(Q_pad, a, b)`` → ``(Q, a, b)`` with μ split, in ONE
    all-to-all over ('x','y').

    ``split='xy'``: a over 'x' and b over 'y' (``P(None,'x','y')``, V);
    ``split='mu'``: a over ('x','y') (``P(None,('x','y'),None)``, shell, ζ tile).
    """
    key = ('to_mu_owner', _mesh_id(mesh), int(Q), split)
    fn = _kernel_cache.get(key)
    if fn is not None:
        return fn
    px, py = int(mesh.shape['x']), int(mesh.shape['y'])
    P_ = px * py
    out = P(None, 'x', 'y') if split == 'xy' else P(None, _XY, None)

    def blocks(x):
        """(n, a, b) → (P, n, a', b'): the block rank p = x·py + y owns, first."""
        n, a, b = x.shape
        if split == 'xy':
            return x.reshape(n, px, a // px, py, b // py).transpose(
                1, 3, 0, 2, 4).reshape(P_, n, a // px, b // py)
        return x.reshape(n, P_, a // P_, b).transpose(1, 0, 2, 3)

    @partial(shard_map, mesh=mesh, in_specs=(_ACC_SPEC,),
             out_specs=out, check_vma=False)
    def f(x):                        # (Q_pad/P, a, b): the q block this rank owns
        x = jax.lax.all_to_all(blocks(x), _XY, 0, 0, tiled=True)
        x = x.reshape((-1,) + x.shape[2:])             # q blocks in rank order
        return x[:Q]
    fn = jax.jit(f)
    _kernel_cache[key] = fn
    return fn


def _finish_v(mesh, Q):
    """Accumulator → ``(Q, μ, μ)`` at ``P(None, 'x', 'y')``."""
    return _to_mu_owner(mesh, Q, 'xy')


def _finish_shell(mesh, Q):
    """Shell accumulator → ``(Q, μ, n_shell)`` at ``P(None, ('x','y'), None)``."""
    return _to_mu_owner(mesh, Q, 'mu')


def _v_from_m(mesh, solver_kind, n_log):
    """Debug check: V = conj(C⁺) M conj(C⁺) by the same per-q solver (two applications)."""
    key = ('v_from_m', _mesh_id(mesh), solver_kind, int(n_log))
    fn = _kernel_cache.get(key)
    if fn is None:
        one = _logical_solve(solver_kind, n_log)
        acc = _ACC_SPEC
        f_spec = _factor_specs(solver_kind)

        @partial(shard_map, mesh=mesh, in_specs=(f_spec, acc), out_specs=acc,
                 check_vma=False)
        def k(F, M):
            X = jax.vmap(one)(F, jnp.conj(M))                 # C⁻¹ M*
            return jnp.conj(jax.vmap(one)(F, jnp.conj(jnp.swapaxes(X, -1, -2))))
        fn = jax.jit(k)
        _kernel_cache[key] = fn
    return fn


def _host_tile_to_device(mesh, spec, shape, local_tiles):
    """This process's host tiles → one sharded array, through the collectives service.

    ``common.collectives.restore_from_host`` is the one place this process
    places host shards on its own devices (no cross-process traffic).
    """
    from common.collectives import HostSpill, restore_from_host
    return restore_from_host(HostSpill(
        shape=tuple(int(v) for v in shape),
        sharding=NamedSharding(mesh, spec),
        shards=[(dev, np.ascontiguousarray(a)) for dev, a in local_tiles.items()]))


def _slots_to_packed(mesh):
    """Store slot order → packed centroid order on the (unsharded) μ axis."""
    key = ('slots_to_packed', _mesh_id(mesh))
    fn = _kernel_cache.get(key)
    if fn is None:
        spec = P(_XY, None, None)

        @partial(shard_map, mesh=mesh, in_specs=(spec, P()), out_specs=spec,
                 check_vma=False)
        def _g(x, pfs):
            # -1: a layout pad centroid, in no batch; its Z row is exactly zero.
            y = jnp.take(x, jnp.clip(pfs, 0, None), axis=1)
            live = (pfs >= 0)[None, :, None]
            return jnp.where(live, y, 0)
        fn = jax.jit(_g)
        _kernel_cache[key] = fn
    return fn
