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

import contextlib
import math
import os
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache, partial
from typing import NamedTuple

import numpy as np
import jax
from lxkit import ordered_psum, ordered_psum_scatter
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from jax import shard_map
from common import timing
from common.wfn_transforms import _plane_geometry
from common.log import get_logger, record
from runtime.padding import pad_to_axis, padded_axis

log = get_logger(__name__)

_XY = ('x', 'y')
_kernel_cache: dict = {}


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
) -> tuple[int, int]:
    """Return ``(nb_c_1, nb_c_2)`` Stage-0 band-chunk widths matching :func:`make_route_g_kernel`.

    Caps ``nb_cap`` by both ``X_B`` (``<= TILE_BYTES // 8``) and ``psi_c``:
    ``<= TILE_BYTES // 4`` on resident/legacy paths, or ``<= TILE_BYTES // 8``
    (128 MiB) when ``psi_source == 'host'`` so 2 in-flight async H2D chunks +
    ``conj(psi_c)`` stay ``<= 384 MiB`` (strictly below the 512 MiB model).
    """
    from runtime.tiles import TILE_BYTES
    xb_per_band = max(1, 16 * int(n_pc) * int(ns) * int(b))
    psi_per_band = max(1, 16 * int(n_pc) * int(ns) * max(1, int(ngk_l)))
    if nb_chunk is None:
        psi_cap = (TILE_BYTES // 8) if psi_source == 'host' else (TILE_BYTES // 4)
        nb_cap = max(1, min((TILE_BYTES // 8) // xb_per_band,
                            psi_cap // psi_per_band))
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
    in_kernel_qsel = q_sel if (stop_at != 'kconv' and (q_neg is None or fft_close)) else None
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
        equal_windows,
        None if zc_compact is None else hash(zc_compact.tobytes()), stop_at,
    )
    return dict(
        P_=P_, c=c, c_out=c_out, n_ch=n_ch, n_src=n_src, ns=int(ns), nk=nk, N=N,
        n_a=n_a, n_b=n_b, n_c=n_c, b_ax=b_ax, c_ax=c_ax, ps=ps,
        n_pg=int(n_pg), n_blk=n_blk, n_gb=n_gb, n_pb=n_pb,
        q_sel=q_sel, Q=Q, q_neg=q_neg, qv=qv, vertices=vertices,
        vertex_terms=vertex_terms, equal_windows=equal_windows, n_lr=n_lr,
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
    band_offset: int = 0,
) -> jax.Array:
    """Band-chunked O(width) gather of ``xb (n_pc, width, ns, b)`` from ``psi_nmu_parent``.

    Restores strict ``O(1)`` Stage-0 HBM in ``nb_face``: directly gathers ONLY
    the ``width`` bands of the active band chunk and ``b`` centroid slots into
    ``(n_pc, width, ns, b)`` without ever materializing an ``O(nb_face / px)``
    full-band ``xb_p_x`` buffer.
    """
    nb_loc_f = int(psi_face.shape[1])
    mu_loc = int(psi_face.shape[3])
    psi_p = jax.lax.dynamic_slice_in_dim(psi_face, p0, n_pc, axis=0)
    if ns < int(psi_p.shape[2]):
        psi_p = psi_p[:, :, :ns, :]
    if zero_small_spinors and int(psi_p.shape[2]) == 4:
        psi_p = psi_p.at[:, :, 2:, :].set(0.0)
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
):
    """Cached donated Stage-0 band-chunk update (reuses ``psi_nmu_parent`` or SphereBoxPlan FFT)."""
    from isdf.pair_kernels import pair_projectors_lr
    grid_i = tuple(int(v) for v in fft_grid)
    face_direct_b = bool(use_psi_face and face_direct)
    n_pc_i = None if (not face_direct_b or n_pc is None) else int(n_pc)
    ns_i = None if (not face_direct_b or ns is None) else int(ns)
    z_small_b = bool(face_direct_b and zero_small_spinors)
    key = ('route_g_s0_step', _mesh_id(mesh), grid_i, int(width), bool(both),
           bool(use_psi_face), bool(on_grid), int(band_offset),
           face_direct_b, n_pc_i, ns_i, z_small_b)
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
    FACE_ = P(None, 'x', None, 'y')
    G3_ = P(None, _XY, None)

    if face_direct_b:
        if n_pc_i is None or ns_i is None:
            raise ValueError("_route_g_stage0_step_kernel(face_direct=True) requires n_pc and ns")
        if both:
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
                    zero_small_spinors=z_small_b, band_offset=b_off_i)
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
                    zero_small_spinors=z_small_b, band_offset=b_off_i)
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
                d = jax.lax.all_to_all(d, _XY, split_axis=2, concat_axis=4, tiled=True)
                return jnp.pad(d, ((0, 0), (0, 0), (0, 0), (0, 0), (0, 1)))
        else:
            @partial(shard_map, mesh=mesh, in_specs=(D_LOC, D_LOC),
                     out_specs=D_OWN, check_vma=False)
            def _sc(d_l, d_r):
                d = jnp.stack((d_l, d_r), axis=2).reshape(n_pc_i, ns_i, 2, P_, c_i, ns_i, -1)
                d = jnp.moveaxis(d, 3, 2).reshape(n_pc_i, ns_i, P_ * 2 * c_i, ns_i, -1)
                d = jax.lax.all_to_all(d, _XY, split_axis=2, concat_axis=4, tiled=True)
                return jnp.pad(d, ((0, 0), (0, 0), (0, 0), (0, 0), (0, 1)))
        fn = jax.jit(_sc)
    else:
        if equal_windows:
            @partial(shard_map, mesh=mesh, in_specs=(D_OWN, D_LOC, P()),
                     out_specs=D_OWN, check_vma=False)
            def _sc(D, d_l, p0):
                d = d_l.reshape(n_pc_i, ns_i, P_ * c_i, ns_i, -1)
                d = jax.lax.all_to_all(d, _XY, split_axis=2, concat_axis=4, tiled=True)
                return jax.lax.dynamic_update_slice_in_dim(D, d, p0, axis=0)
        else:
            @partial(shard_map, mesh=mesh, in_specs=(D_OWN, D_LOC, D_LOC, P()),
                     out_specs=D_OWN, check_vma=False)
            def _sc(D, d_l, d_r, p0):
                d = jnp.stack((d_l, d_r), axis=2).reshape(n_pc_i, ns_i, 2, P_, c_i, ns_i, -1)
                d = jnp.moveaxis(d, 3, 2).reshape(n_pc_i, ns_i, P_ * 2 * c_i, ns_i, -1)
                d = jax.lax.all_to_all(d, _XY, split_axis=2, concat_axis=4, tiled=True)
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


class RouteGHostPipeline:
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
        on_grid: bool = False,
        zero_small_spinors: bool = False,
        band_offset: int = 0,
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
        self.psi_face_shape = (
            None if psi_face_shape is None else tuple(int(v) for v in psi_face_shape)
        )
        if self.use_psi_face and self.psi_face_shape is None:
            raise ValueError("RouteGHostPipeline(use_psi_face=True) requires psi_face_shape")
        self.on_grid = bool(on_grid)
        self.zero_small_spinors = bool(zero_small_spinors)
        self.band_offset = int(band_offset)

        self.nb_c_1, self.nb_c_2 = route_g_band_chunk_widths(
            n_pc=self.n_pc, ns=self.ns, b=self.b, ngk_l=self.ngk_l,
            nb_tot=self.nb_l_tot, nb_l_split=self.nb_l_split,
            nb_r_tot=(self.nb_r_tot if self.split_lr_psi else None),
            nb_chunk=nb_chunk, equal_windows=self.equal_windows,
            split_lr_psi=self.split_lr_psi, psi_source='host',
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
        self._face_sharding = NamedSharding(mesh, P(None, 'x', None, 'y'))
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
        self._executor: ThreadPoolExecutor | None = None
        self._executor_finalizer = None
        self._active_executor: ThreadPoolExecutor | None = None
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

    def _get_executor(self) -> ThreadPoolExecutor:
        """Lazily create and reuse ONE persistent 1-thread H2D executor across mu-batches."""
        if self._executor is None:
            ex = ThreadPoolExecutor(max_workers=1, thread_name_prefix="route_g_h2d")
            self._executor = ex
            self._executor_finalizer = weakref.finalize(self, ex.shutdown, wait=True)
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
                zero_small_spinors=self.zero_small_spinors)
            if self.use_psi_face:
                face_abs = S(self.psi_face_shape, jnp.complex128, sharding=self._face_sharding)
                slots_abs = S((self.b,), jnp.int32, sharding=self.rep)
                live_abs = S((self.b,), jnp.float64, sharding=self.rep)
                if both:
                    ex, _ = _compile_phase(
                        fn, (d_loc_abs, d_loc_abs), psi_abs, face_abs, slots_abs,
                        live_abs, i32_abs, w_abs, w_abs, i32_abs, i32_abs, i32_abs)
                else:
                    ex, _ = _compile_phase(
                        fn, d_loc_abs, psi_abs, face_abs, slots_abs,
                        live_abs, i32_abs, w_abs, i32_abs, i32_abs, i32_abs)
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

            def _consume_segment(acc, seg_desc, xb_p_cur, p0_dev_cur):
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
                    packed_chunk = nxt_fut.result()
                    nxt_fut = None
                    # Place worker-packed host buffers on device strictly on the main thread
                    # (ZERO JAX / PJRT off-thread calls!).
                    cur_chunk = self._enqueue_device_chunk(packed_chunk)
                    if self.use_psi_face:
                        if both:
                            acc, tok = step_ex(
                                acc, cur_chunk, psi_nmu_parent, slots, live, p0_dev_cur,
                                w_a, w_b, b0_devs[k], off_devs[k], hi_devs[k])
                        else:
                            acc, tok = step_ex(
                                acc, cur_chunk, psi_nmu_parent, slots, live, p0_dev_cur,
                                w_a, b0_devs[k], off_devs[k], hi_devs[k])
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
                        D_l = _consume_segment(self._zeros_d_loc_ex(), seg1, ph, p0_dev)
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
                            D_r = _consume_segment(D_r, seg2, ph, p0_dev)
                    elif self.equal_windows:
                        D_l = _consume_segment(self._zeros_d_loc_ex(), seg1, ph, p0_dev)
                    elif seg2 is not None:
                        D_l, D_r = _consume_segment(
                            (self._zeros_d_loc_ex(), self._zeros_d_loc_ex()), seg1, ph, p0_dev)
                        D_r = _consume_segment(D_r, seg2, ph, p0_dev)
                    else:
                        D_l, D_r = _consume_segment(
                            (self._zeros_d_loc_ex(), self._zeros_d_loc_ex()), seg1, ph, p0_dev)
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
            except BaseException:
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

        with timing.section("zeta_fit.mubatch.planes") as _sec_planes:
            rows = self.planes_ex(D, kvecs, cyl, zt, unf, lt)
            _sec_planes.watch(rows)
        del D
        return rows

    def __enter__(self) -> "RouteGHostPipeline":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _shutdown_executor(self) -> None:
        """Tear down the persistent H2D worker executor (if live)."""
        self._active_executor = None
        fin = self._executor_finalizer
        ex = self._executor
        self._executor_finalizer = None
        self._executor = None
        if fin is not None:
            fin()
        elif ex is not None:
            ex.shutdown(wait=True)

    def close(self) -> None:
        """Shut down persistent H2D worker and release reusable host ring buffers."""
        self._shutdown_executor()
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
                        on_grid: bool = False,
                        zero_small_spinors: bool = False,
                        band_offset: int = 0):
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
    # The last parent chunk starts early; its repeated parents rewrite the same rows.
    p0s = np.minimum(np.arange(-(-n_src // n_pc)) * n_pc, n_src - n_pc).astype(np.int32)
    split_lr_psi = bool(split_lr_psi)
    if split_lr_psi and equal_windows:
        raise ValueError("make_route_g_kernel: split_lr_psi=True requires equal_windows=False")
    nb_l_split_i = None if nb_l_split is None else int(nb_l_split)
    nb_chunk_i = None if nb_chunk is None else max(1, int(nb_chunk))
    use_psi_face = bool(use_psi_face)
    on_grid = bool(on_grid)
    zero_small_spinors = bool(zero_small_spinors)
    band_offset_i = int(band_offset)
    fft_grid_i = tuple(int(v) for v in fft_grid)
    px_i = int(mesh.shape['x'])
    py_i = int(mesh.shape['y'])
    key = ('route_g', *spec['spec_key'], int(n_pc), nb_chunk_i,
           nb_l_split_i, split_lr_psi, use_psi_face, on_grid,
           zero_small_spinors, band_offset_i)
    hit = _kernel_cache.get(key)
    if hit is not None:
        return hit

    planes_local = _build_route_g_planes_local(spec)
    G_ = P(None, None, None, _XY)
    R_ = P(_XY)
    psi_in_spec = (G_, G_) if split_lr_psi else G_
    src5_spec = P(None, 'x', None, 'y') if use_psi_face else P(None, _XY, None)
    base_in_specs = (psi_in_spec, P(), P(), P(), src5_spec, P(), P(), P(), P(),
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

        nb_c_1, nb_c_2 = route_g_band_chunk_widths(
            n_pc=n_pc, ns=ns, b=b, ngk_l=ngk_l, nb_tot=nb_l_tot,
            nb_l_split=nb_l_split_i, nb_r_tot=(nb_r_tot if split_lr_psi else None),
            nb_chunk=nb_chunk_i, equal_windows=equal_windows,
            split_lr_psi=split_lr_psi)

        def source(D, p0):
            """Steps 1-3 for the n_pc parents from p0, written into the owner's D̃."""
            sl = lambda a: jax.lax.dynamic_slice_in_dim(a, p0, n_pc, axis=0)
            if not use_psi_face:
                kvecs_p = sl(kvecs)
                g3_p = sl(g3)

            def _fetch_psi(src, b0, width):
                if int(src.shape[1]) == width:
                    return src
                return jax.lax.dynamic_slice_in_dim(src, b0, width, axis=1)

            def _eval_xb(psi_c, b0, width):
                if use_psi_face:
                    # Fast O(width) path: band-chunked gather directly from resident
                    # psi_nmu_parent (g3 arg = psi_face, xmu arg = slots).
                    # Zero FFTs, zero direct-DFT phase GEMMs, zero O(nb_face) xb_p_x!
                    return _gather_xb_chunk_from_face(
                        g3, xmu, live, p0, b0, width,
                        n_pc=n_pc, ns=ns, px=px_i, py=py_i,
                        zero_small_spinors=zero_small_spinors,
                        band_offset=band_offset_i)
                return _eval_xb_via_sphere_fft(
                    psi_c, g3_p, kvecs_p, xmu, live,
                    fft_grid=fft_grid_i, mesh=mesh, on_grid=on_grid)

            def _x_and_gemm_one(psi_c, w_c, b0, width):
                x_t = jnp.transpose(_eval_xb(psi_c, b0, width), (0, 2, 3, 1))
                return jnp.einsum('kamn,kndr->kamdr', x_t * w_c, psi_c)

            def _x_and_gemm_lr(psi_c, wl_c, wr_c, b0, width):
                return pair_projectors_lr(_eval_xb(psi_c, b0, width), psi_c, wl_c, wr_c)

            def _scan_band_range(src, w_a, w_b, b_start, b_len, width, d_init, *, both: bool):
                if b_len <= width:
                    b0 = jnp.int32(b_start)
                    psi_c = _fetch_psi(src, b0, b_len)
                    wa_c = (w_a if (b_start == 0 and int(w_a.shape[0]) == b_len)
                            else jax.lax.dynamic_slice_in_dim(w_a, b0, b_len, axis=0))
                    if both:
                        wb_c = (w_b if (b_start == 0 and int(w_b.shape[0]) == b_len)
                                else jax.lax.dynamic_slice_in_dim(w_b, b0, b_len, axis=0))
                        dl_c, dr_c = _x_and_gemm_lr(psi_c, wa_c, wb_c, b0, b_len)
                        return ((dl_c, dr_c) if d_init is None
                                else (d_init[0] + dl_c, d_init[1] + dr_c))
                    d_c = _x_and_gemm_one(psi_c, wa_c, b0, b_len)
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
                        dl_c, dr_c = _x_and_gemm_lr(psi_c, wa_c, wb_c, b0, width)
                        return (acc[0] + dl_c, acc[1] + dr_c), None
                    d_c = _x_and_gemm_one(psi_c, wa_c, b0, width)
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
                src_l = sl(psi_bar[0])
                src_r = sl(psi_bar[1])
                D_l = _scan_band_range(src_l, w_l, None, 0, nb_l_tot, nb_c_1, None, both=False)
                d_zero = jnp.zeros_like(D_l)
                inc = jnp.asarray(include_l_in_r, dtype=jnp.float64)
                D_r0 = jnp.where(inc != 0.0, inc * D_l, d_zero)
                D_r = _scan_band_range(src_r, w_r, None, 0, nb_r_tot, nb_c_2, D_r0, both=False)
                Ds = (D_l, D_r)
            elif equal_windows:
                src = sl(psi_bar)
                Ds = (_scan_band_range(src, w_l, None, 0, nb_l_tot, nb_c_1, None, both=False),)
            elif nb_l_split_i is not None and 0 < nb_l_split_i < nb_l_tot:
                # 2-phase Stage-0 scan: Scan 1 over [0, nb_l_split) updates (D_l, D_r);
                # Scan 2 over [nb_l_split, nb_tot) updates D_r ONLY (skips zero w_l GEMM).
                src = sl(psi_bar)
                D_l, D_r = _scan_band_range(
                    src, w_l, w_r, 0, nb_l_split_i, nb_c_1, None, both=True)
                D_r = _scan_band_range(
                    src, w_r, None, nb_l_split_i, nb_l_tot - nb_l_split_i, nb_c_2, D_r, both=False)
                Ds = (D_l, D_r)
            else:
                src = sl(psi_bar)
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
    Returns the rank-agreed admitted peak bytes ``max_rank(_local_bytes(carries) + peak)``.
    """
    from common.gpu_utils import device_budget_bytes
    from lxkit import memory
    from runtime.aot_memory import agreed_chunk
    device_budget_bytes()
    got = -agreed_chunk(-int(_local_bytes(carries) + peak))
    price = memory.priced(got, label + " (compiled phases and retained carriers)", increment=True)
    memory.admit(label, price, memory.room(bucketed=False))
    memory.book(price)
    return int(got)


def _should_use_1q_host_v(
    consume_fit_factor: bool,
    qm_bytes: int,
    m_bytes: int,
    tile_bytes: int,
    room_bytes: int,
    *,
    Q: int = 2,
    b_is_host_spill: bool = False,
    with_v: bool = True,
    is_accel: bool = True,
    force_1q_host_v: bool = False,
) -> bool:
    """Single source of truth for 1-q ``QHostSpill`` V_q routing (precompile + execute)."""
    if int(Q) <= 1:
        return False
    if b_is_host_spill:
        return True
    if with_v:
        if force_1q_host_v:
            return True
        resident_need = int(qm_bytes) + int(m_bytes) + int(tile_bytes)
        return bool(is_accel and consume_fit_factor and resident_need > int(room_bytes))
    return bool(is_accel and int(tile_bytes) > int(room_bytes))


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
    use_rank_local = bool(getattr(st, '_uses_rank_local_slots', st.placement == 'host'))
    x_local = False
    if layout == 'face':
        src_pfs = st._face_host_pfs if use_rank_local else st._pfs
        x_local = _is_x_local_pfs(src_pfs, int(st.mesh.shape['x']), slots)
    key = ('store_read', _mesh_id(st.mesh), 'host' if use_rank_local else 'disk', layout, q_eff, q_pad_eff,
           slots, st.mu_pad, st.g_tile, x_local, single_q)
    if key not in _kernel_cache:
        pfs = jax.ShapeDtypeStruct((st.mu_pad,), jnp.int32,
                                   sharding=NamedSharding(st.mesh, P()))
        if layout == 'face':
            if use_rank_local:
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
            if use_rank_local:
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


_DEFAULT_ZSTORE_ASYNC_STAGE_BYTES = 256 << 20
_MAX_ZSTORE_ASYNC_STAGE_BYTES = 512 << 20


def _probe_contiguous_zstore_dataset(
    path: str,
    expected_shape: tuple[int, int, int, int],
    *,
    expected_dtype=np.complex128,
    mesh: Mesh | None = None,
) -> dict | None:
    """Thin public ``SlabIO.probe_contiguous`` adapter for ``ZStore`` dataset ``'Z'``."""
    from file_io.slab_io import SlabIO

    return SlabIO.probe_contiguous(
        path,
        "Z",
        expected_shape=tuple(int(s) for s in expected_shape),
        expected_dtype=np.dtype(expected_dtype),
        mesh=mesh,
        require_committed=True,
    )


class _ZStorePosixTilePrefetcher:
    """Thin compatibility adapter delegating contiguous ``Z`` reads to ``SlabIO.open_contig_local``.

    Production ``ZStore`` prefetching routes directly through :meth:`SlabIO.open_prefetch`;
    this adapter exists solely to preserve unit-test contracts exercising per-rank offset plans
    without any raw POSIX calls in ``zeta_mubatch.py``.
    """

    def __init__(
        self,
        path: str,
        *,
        file_offset: int,
        n_Gt: int,
        Q: int,
        Q_pad: int,
        slots: int,
        g_tile: int,
        P_: int,
        mesh: Mesh,
        face_layout: bool,
        single_q: bool,
        global_shape: tuple[int, int, int, int],
        sharding: NamedSharding,
        dev_plans: list[tuple[object, int, int, int, int, tuple[int, int, int, int]]],
        dtype=np.complex128,
    ) -> None:
        del file_offset, P_, global_shape, sharding
        self._path = os.fspath(path)
        self._n_Gt = int(n_Gt)
        self._Q = int(Q)
        self._Q_pad = int(Q_pad)
        self._slots = int(slots)
        self._g_tile = int(g_tile)
        self._mesh = mesh
        self._face_layout = bool(face_layout)
        self._single_q = bool(single_q)
        self._dev_plans = list(dev_plans)
        self._dtype = np.dtype(dtype)
        self._handle = None
        self._buf_slots: tuple[list[tuple[object, np.ndarray]], list[tuple[object, np.ndarray]]] | None = None

    def __enter__(self) -> "_ZStorePosixTilePrefetcher":
        from file_io.slab_io import SlabIO

        self._handle = SlabIO.open_contig_local(
            self._path,
            {"Z": ((self._n_Gt, self._Q, self._slots, self._g_tile), self._dtype)},
            mode="r",
            mesh=self._mesh,
            require_committed=False,
        )
        if self._handle is None:
            raise RuntimeError(f"_ZStorePosixTilePrefetcher: {self._path} is not contiguous")
        slot0 = [(dev, np.empty(sh, dtype=self._dtype, order="C"))
                 for dev, _, _, _, _, sh in self._dev_plans]
        slot1 = [(dev, np.empty(sh, dtype=self._dtype, order="C"))
                 for dev, _, _, _, _, sh in self._dev_plans]
        self._buf_slots = (slot0, slot1)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _read_into_slot(self, slot_idx: int, t: int, q_idx: int | None) -> None:
        h = self._handle
        slots_pair = self._buf_slots
        if h is None or slots_pair is None:
            raise RuntimeError("_ZStorePosixTilePrefetcher is closed")
        bufs = slots_pair[slot_idx]
        t_i = int(t)
        for (_, q_lo, q_hi, mu_lo, mu_hi, _), (_, buf) in zip(self._dev_plans, bufs):
            if self._face_layout:
                if self._single_q:
                    arr = h.read_block("Z", (t_i, int(q_idx), mu_lo, 0), (1, 1, mu_hi - mu_lo, self._g_tile))
                else:
                    arr = h.read_block("Z", (t_i, 0, mu_lo, 0), (1, self._Q, mu_hi - mu_lo, self._g_tile))
                np.copyto(buf, arr)
            elif self._single_q:
                if q_lo == 0:
                    arr = h.read_block("Z", (t_i, int(q_idx), 0, 0), (1, 1, self._slots, self._g_tile))
                    np.copyto(buf, arr)
                else:
                    buf.fill(0)
            else:
                valid_q = max(0, min(q_hi, self._Q) - q_lo)
                if valid_q > 0:
                    arr = h.read_block("Z", (t_i, q_lo, 0, 0), (1, valid_q, self._slots, self._g_tile))
                    np.copyto(buf[0, :valid_q], arr[0])
                if valid_q < (q_hi - q_lo):
                    buf[0, valid_q:] = 0

    def close(self) -> None:
        h = self._handle
        self._handle = None
        if h is not None:
            h.close()
        self._buf_slots = None


def _safe_delete_array(arr) -> None:
    """Release a device ``jax.Array`` if it is still live."""
    if isinstance(arr, jax.Array) and hasattr(arr, "delete") and not arr.is_deleted():
        arr.delete()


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
                 packed_from_slot=None, n_batch: int | None = None,
                 async_write: bool | None = None,
                 async_stage_bytes: int = _DEFAULT_ZSTORE_ASYNC_STAGE_BYTES,
                 disk_backend: str = "rank_local",
                 unlink_on_open: bool = True):
        """``q_axis``: stored q rows (carrier a multiple of P); ``g_axis``: the
        ζ sphere cut into whole G tiles (divisor = ``G_tile``).  Both are
        ``runtime.padding.PaddedAxis`` records the kernel and the finalize share.

        ``disk_backend`` selects the backing storage when ``placement == 'disk'``:
        ``'rank_local'`` (default) uses :class:`file_io.slab_io.ZDiskSpill`
        (one rank-local contiguous binary file per MPI rank with batch-major
        layout and async Pass-2 host strip RMW), while ``'phdf5'`` preserves
        the shared collective HDF5 :class:`file_io.slab_io.SlabIO` backend.

        ``async_write`` defaults to ``(placement == 'disk')``: disk-backed
        stores run bounded async background writing, while host-placed stores
        skip the extra thread pool and staging memcpy so drivers retain
        GPU/D2H batch lookahead overlap.
        """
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
        stage_req = int(async_stage_bytes)
        if stage_req <= 0:
            raise ValueError(f"ZStore: async_stage_bytes must be > 0, got {async_stage_bytes}")
        self._stage_cap = min(stage_req, _MAX_ZSTORE_ASYNC_STAGE_BYTES)
        self._disk_backend = str(disk_backend)
        if self._disk_backend not in ("rank_local", "phdf5"):
            raise ValueError(
                f"ZStore: unknown disk_backend {disk_backend!r} "
                "(expected 'rank_local' or 'phdf5')"
            )
        self._async_write = (str(placement) == "disk") if async_write is None else bool(async_write)
        self._pending_future = None
        self._prev_ffi_tiled: jax.Array | None = None
        self._stage_buf: np.ndarray | None = None
        self._closed = False
        self.g_tile = g_axis.divisor
        self.n_Gt = g_axis.carrier // g_axis.divisor
        self.n_batch = (-(-self.mu_pad // self.b) if n_batch is None
                        else int(n_batch))
        self.Q_pad = q_axis.carrier
        self.placement = str(placement)
        self._is_rank_local_disk = (
            self.placement == 'disk' and self._disk_backend == 'rank_local'
        )
        self._zspill = None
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
        self._is_ffi_disk = False
        self._io = None
        self._tile_prefetcher = None
        self._tile_pf_io = None
        self._tile_pf_mode_key: tuple[bool, bool] | None = None
        self._tile_pf_tokens: dict[tuple[int, int | None], object] = {}
        self._tile_prefetcher_probed: tuple[bool, bool] | None = None
        self._batch_prefetcher = None
        self._batch_pf_tokens: dict[int, object] = {}
        self._posix_tiles_read: int = 0
        self._slabio_tiles_read: int = 0
        self._writer_exec: ThreadPoolExecutor | None = None
        self._exec_finalizer = None
        if self.placement == 'host':
            if self._async_write:
                self._writer_exec = ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="zstore-write",
                )
                self._exec_finalizer = weakref.finalize(
                    self, self._writer_exec.shutdown, wait=True,
                )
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
            if scratch_path is None:
                raise ValueError("ZStore(disk) needs scratch_path")
            self.path = str(scratch_path)
            if self._is_rank_local_disk:
                from file_io.slab_io import ZDiskSpill
                scratch_dir = os.path.dirname(os.path.abspath(self.path)) or "."
                tag = os.path.basename(self.path) or "zstore"
                spill_stage = min(
                    _MAX_ZSTORE_ASYNC_STAGE_BYTES,
                    max(4096, 2 * self._stage_cap),
                )
                self._zspill = ZDiskSpill(
                    n_batch=self.n_batch,
                    n_Gt=self.n_Gt,
                    Q=self.Q,
                    c=self.c,
                    g_tile=self.g_tile,
                    local_devices=list(mesh.local_devices),
                    scratch_dir=scratch_dir,
                    tag=tag,
                    dtype=np.complex128,
                    max_stage_bytes=spill_stage,
                    async_write=self._async_write,
                    unlink_on_open=bool(unlink_on_open),
                )
                if self._async_write:
                    self._writer_exec = self._zspill._ensure_write_exec()
            else:
                from file_io.slab_io import SlabIO
                if self._async_write:
                    self._writer_exec = ThreadPoolExecutor(
                        max_workers=1, thread_name_prefix="zstore-write",
                    )
                    self._exec_finalizer = weakref.finalize(
                        self, self._writer_exec.shutdown, wait=True,
                    )
                expected_bytes = (
                    int(self.n_Gt) * int(self.Q) * int(self.n_batch) * int(self.b)
                    * int(self.g_tile) * 16
                )
                self._io = SlabIO(
                    self.path, mode='w', mesh=mesh, expected_bytes=expected_bytes
                )
                try:
                    self._is_ffi_disk = int(getattr(self._io, "retained_previous_write_inputs", 0)) > 0
                    self._io.create_dataset(
                        'Z', shape=(self.n_Gt, self.Q, self.n_batch * self.b,
                                    self.g_tile), dtype=np.complex128)
                except BaseException as exc:
                    io = self._io
                    self._io = None
                    if io is not None:
                        io._context_error = exc
                        if getattr(io, "_backend", None) is not None:
                            io._backend._context_error = exc
                        try:
                            io.close()
                        except BaseException as _close_exc:
                            log.debug("ZStore.__init__ unwind io.close() failed: %s", _close_exc)
                    if self._exec_finalizer is not None:
                        self._exec_finalizer.detach()
                        self._exec_finalizer = None
                    if self._writer_exec is not None:
                        self._writer_exec.shutdown(wait=True)
                        self._writer_exec = None
                    raise
        else:
            raise ValueError(f"ZStore: unknown placement {placement!r}")

    @property
    def _uses_rank_local_slots(self) -> bool:
        """True when each rank stores its own ``(n_batch, c)`` rows directly (host or rank-local disk)."""
        return (self.placement == 'host') or self._is_rank_local_disk

    @property
    def async_write_enabled(self) -> bool:
        """True when strictly bounded 1-batch async writing is active."""
        return bool(self._async_write and self._writer_exec is not None)

    @property
    def async_stage_bytes(self) -> int:
        """Configured upper bound (bytes) on the single reusable host staging buffer."""
        return int(self._stage_cap)

    @property
    def stage_buffer_bytes(self) -> int:
        """Allocated bytes of the single reusable host staging buffer (always ``<= async_stage_bytes``)."""
        return 0 if self._stage_buf is None else int(self._stage_buf.nbytes)

    def _ensure_stage_buf(self, n_elem: int) -> np.ndarray:
        """Return a view of the single reusable complex128 staging buffer (strictly ``<= _stage_cap``)."""
        max_elems = max(1, self._stage_cap // 16)
        need = min(max(1, int(n_elem)), max_elems)
        if self._stage_buf is None or self._stage_buf.size < need:
            self._stage_buf = np.empty((need,), dtype=np.complex128)
        return self._stage_buf[:need]

    def _wait_async(
        self, *, suppress_error: bool = False, agree: bool = False, drain_zspill: bool = True,
    ) -> None:
        """Drain the single in-flight async write (future, FFI backend, or ZDiskSpill)."""
        fut = self._pending_future
        if fut is not None:
            self._pending_future = None
            t0 = time.perf_counter()
            try:
                fut.result()
            except BaseException:
                if not suppress_error:
                    raise
            finally:
                self.t_write += time.perf_counter() - t0
        prev_tiled = self._prev_ffi_tiled
        if prev_tiled is not None:
            self._prev_ffi_tiled = None
            t0 = time.perf_counter()
            try:
                if self._io is not None:
                    self._io.sync_writes()
            except BaseException:
                if not suppress_error:
                    raise
            finally:
                _safe_delete_array(prev_tiled)
                self.t_write += time.perf_counter() - t0
        if drain_zspill and self._is_rank_local_disk and self._zspill is not None:
            t0 = time.perf_counter()
            try:
                self._zspill.flush(agree=bool(agree))
            except BaseException:
                if not suppress_error:
                    raise
            finally:
                self.t_write += time.perf_counter() - t0

    def _commit_host_stream_shard_tiled(self, dev_id: int, tiled_gt_q_c_g,
                                        beta_i: int, accumulate: bool) -> None:
        """Stream an already GPU-transposed shard ``(n_Gt, Q, c, g_tile)`` into ``self._host``.

        Each strip is extracted via a single cached ``jax.lax.dynamic_slice``
        kernel (constant strip width via ``_strip_schedule`` -> 1 XLA compile
        regardless of offsets or non-divisible tails) and converted via
        ``np.asarray(...)`` at ``<= self._stage_cap`` (``<= 512 MiB``) directly
        into ``self._host`` with ZERO CPU 4-D transpose and ZERO ``_stage_buf``
        double-copy.
        """
        from common.collectives import _strip_schedule

        dst = self._host[dev_id]
        is_jax = isinstance(tiled_gt_q_c_g, jax.Array)
        i0_zero = np.int32(0)
        max_elems = max(1, self._stage_cap // 16)
        gt_elems = self.Q * self.c * self.g_tile
        if gt_elems <= max_elems:
            gt_step = max(1, min(self.n_Gt, max_elems // max(1, gt_elems)))
            slice_fn = _zstore_slice_4d_fn(gt_step, self.Q, self.c, self.g_tile) if is_jax else None
            for src_gt0, keep_from, dst_gt0 in _strip_schedule(self.n_Gt, gt_step):
                gn = gt_step - keep_from
                if is_jax:
                    sub = slice_fn(tiled_gt_q_c_g, np.int32(src_gt0), i0_zero, i0_zero, i0_zero)
                    try:
                        arr = np.asarray(sub)
                    finally:
                        _safe_delete_array(sub)
                else:
                    arr = np.asarray(tiled_gt_q_c_g[src_gt0:src_gt0 + gt_step])
                if keep_from > 0:
                    arr = arr[keep_from:]
                if accumulate:
                    dst[dst_gt0:dst_gt0 + gn, :, beta_i] += arr
                else:
                    dst[dst_gt0:dst_gt0 + gn, :, beta_i] = arr
            return
        cg_elems = self.c * self.g_tile
        if cg_elems <= max_elems:
            q_step = max(1, min(self.Q, max_elems // max(1, cg_elems)))
            q_sched = _strip_schedule(self.Q, q_step)
            slice_fn = _zstore_slice_4d_fn(1, q_step, self.c, self.g_tile) if is_jax else None
            for gt0 in range(self.n_Gt):
                gt0_i32 = np.int32(gt0)
                for src_q0, keep_from, dst_q0 in q_sched:
                    qn = q_step - keep_from
                    if is_jax:
                        sub = slice_fn(tiled_gt_q_c_g, gt0_i32, np.int32(src_q0), i0_zero, i0_zero)
                        try:
                            arr = np.asarray(sub)[0]
                        finally:
                            _safe_delete_array(sub)
                    else:
                        arr = np.asarray(tiled_gt_q_c_g[gt0, src_q0:src_q0 + q_step])
                    if keep_from > 0:
                        arr = arr[keep_from:]
                    if accumulate:
                        dst[gt0, dst_q0:dst_q0 + qn, beta_i] += arr
                    else:
                        dst[gt0, dst_q0:dst_q0 + qn, beta_i] = arr
            return
        g_step = max(1, min(self.g_tile, max_elems))
        c_step = max(1, min(self.c, max_elems // max(1, g_step)))
        c_sched = _strip_schedule(self.c, c_step)
        g_sched = _strip_schedule(self.g_tile, g_step)
        slice_fn = _zstore_slice_4d_fn(1, 1, c_step, g_step) if is_jax else None
        for gt0 in range(self.n_Gt):
            gt0_i32 = np.int32(gt0)
            for q0 in range(self.Q):
                q0_i32 = np.int32(q0)
                for src_c0, keep_c, dst_c0 in c_sched:
                    cn = c_step - keep_c
                    c0_i32 = np.int32(src_c0)
                    for src_g0, keep_g, dst_g0 in g_sched:
                        gn_g = g_step - keep_g
                        if is_jax:
                            sub = slice_fn(tiled_gt_q_c_g, gt0_i32, q0_i32, c0_i32, np.int32(src_g0))
                            try:
                                arr = np.asarray(sub)[0, 0]
                            finally:
                                _safe_delete_array(sub)
                        else:
                            arr = np.asarray(
                                tiled_gt_q_c_g[gt0, q0, src_c0:src_c0 + c_step, src_g0:src_g0 + g_step]
                            )
                        if keep_c > 0 or keep_g > 0:
                            arr = arr[keep_c:, keep_g:]
                        if accumulate:
                            dst[gt0, q0, beta_i, dst_c0:dst_c0 + cn, dst_g0:dst_g0 + gn_g] += arr
                        else:
                            dst[gt0, q0, beta_i, dst_c0:dst_c0 + cn, dst_g0:dst_g0 + gn_g] = arr

    def _commit_serial_disk_shard(self, mu0: int, tiled_gt_q_c_g, beta_i: int) -> None:
        """Stream an already GPU-transposed shard ``(n_Gt, Q, c, g_tile)`` to serial ``SlabIO``."""
        from common.collectives import _strip_schedule

        base_mu = beta_i * self.b + int(mu0)
        is_jax = isinstance(tiled_gt_q_c_g, jax.Array)
        i0_zero = np.int32(0)
        max_elems = max(1, self._stage_cap // 16)
        gt_elems = self.Q * self.c * self.g_tile
        if gt_elems <= max_elems:
            gt_step = max(1, min(self.n_Gt, max_elems // max(1, gt_elems)))
            slice_fn = _zstore_slice_4d_fn(gt_step, self.Q, self.c, self.g_tile) if is_jax else None
            for src_gt0, keep_from, dst_gt0 in _strip_schedule(self.n_Gt, gt_step):
                gn = gt_step - keep_from
                if is_jax:
                    sub = slice_fn(tiled_gt_q_c_g, np.int32(src_gt0), i0_zero, i0_zero, i0_zero)
                    try:
                        arr = np.asarray(sub)
                    finally:
                        _safe_delete_array(sub)
                else:
                    arr = np.asarray(tiled_gt_q_c_g[src_gt0:src_gt0 + gt_step])
                if keep_from > 0:
                    arr = arr[keep_from:]
                buf = self._ensure_stage_buf(gn * gt_elems).reshape(gn, self.Q, self.c, self.g_tile)
                np.copyto(buf, arr)
                self._io.write_slab('Z', buf, offset=(dst_gt0, 0, base_mu, 0))
            return
        cg_elems = self.c * self.g_tile
        if cg_elems <= max_elems:
            q_step = max(1, min(self.Q, max_elems // max(1, cg_elems)))
            q_sched = _strip_schedule(self.Q, q_step)
            slice_fn = _zstore_slice_4d_fn(1, q_step, self.c, self.g_tile) if is_jax else None
            for gt0 in range(self.n_Gt):
                gt0_i32 = np.int32(gt0)
                for src_q0, keep_from, dst_q0 in q_sched:
                    qn = q_step - keep_from
                    if is_jax:
                        sub = slice_fn(tiled_gt_q_c_g, gt0_i32, np.int32(src_q0), i0_zero, i0_zero)
                        try:
                            arr = np.asarray(sub)[0]
                        finally:
                            _safe_delete_array(sub)
                    else:
                        arr = np.asarray(tiled_gt_q_c_g[gt0, src_q0:src_q0 + q_step])
                    if keep_from > 0:
                        arr = arr[keep_from:]
                    buf = self._ensure_stage_buf(qn * cg_elems).reshape(1, qn, self.c, self.g_tile)
                    np.copyto(buf[0], arr)
                    self._io.write_slab('Z', buf, offset=(gt0, dst_q0, base_mu, 0))
            return
        g_step = max(1, min(self.g_tile, max_elems))
        c_step = max(1, min(self.c, max_elems // max(1, g_step)))
        c_sched = _strip_schedule(self.c, c_step)
        g_sched = _strip_schedule(self.g_tile, g_step)
        slice_fn = _zstore_slice_4d_fn(1, 1, c_step, g_step) if is_jax else None
        for gt0 in range(self.n_Gt):
            gt0_i32 = np.int32(gt0)
            for q0 in range(self.Q):
                q0_i32 = np.int32(q0)
                for src_c0, keep_c, dst_c0 in c_sched:
                    cn = c_step - keep_c
                    c0_i32 = np.int32(src_c0)
                    for src_g0, keep_g, dst_g0 in g_sched:
                        gn_g = g_step - keep_g
                        if is_jax:
                            sub = slice_fn(tiled_gt_q_c_g, gt0_i32, q0_i32, c0_i32, np.int32(src_g0))
                            try:
                                arr = np.asarray(sub)[0, 0]
                            finally:
                                _safe_delete_array(sub)
                        else:
                            arr = np.asarray(
                                tiled_gt_q_c_g[gt0, q0, src_c0:src_c0 + c_step, src_g0:src_g0 + g_step]
                            )
                        if keep_c > 0 or keep_g > 0:
                            arr = arr[keep_c:, keep_g:]
                        buf = self._ensure_stage_buf(cn * gn_g).reshape(1, 1, cn, gn_g)
                        np.copyto(buf[0, 0], arr)
                        self._io.write_slab('Z', buf, offset=(gt0, q0, base_mu + dst_c0, dst_g0))

    def _ensure_io(self, mode: str) -> None:
        """Ensure disk ``self._io`` is open in a compatible mode ('r' or 'a')."""
        if self.placement != 'disk':
            return
        from file_io.slab_io import SlabIO
        if self._io is not None:
            if mode == 'r' or getattr(self._io, 'mode', 'w') != 'r':
                return
            self._io.close()
            self._io = None
        self._io = SlabIO(self.path, mode=mode, mesh=self.mesh)
        self._is_ffi_disk = int(getattr(self._io, "retained_previous_write_inputs", 0)) > 0
        if mode != 'r':
            self._io.create_dataset(
                'Z',
                shape=(self.n_Gt, self.Q, self.n_batch * self.b, self.g_tile),
                dtype=np.complex128,
            )

    def _seal_disk_for_posix_probe(self) -> None:
        """Flush and close any writable ``SlabIO`` handle so rank-0 HDF5 probe sees committed data."""
        self._wait_async()
        if self.placement == 'disk' and self._io is not None:
            self._io.sync_writes()
            if getattr(self._io, 'mode', 'w') != 'r':
                self._io.close()
                self._io = None

    def _tile_slab_geom(
        self, t: int, q_idx: int | None, *, face_layout: bool, single_q: bool,
    ) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int], tuple[int, int, int, int]]:
        """Return ``(offset, shape, valid_shape)`` for ``SlabPrefetcher`` tile read."""
        t_i = int(t)
        if not (0 <= t_i < self.n_Gt):
            raise IndexError(f"ZStore tile t={t_i} out of range [0, {self.n_Gt})")
        slots = int(self.n_batch) * int(self.b)
        if single_q:
            if q_idx is None:
                raise ValueError("ZStore single-q prefetch requires q_idx")
            q_i = int(q_idx)
            if not (0 <= q_i < self.Q):
                raise IndexError(f"ZStore q_idx={q_i} out of range [0, {self.Q})")
        elif q_idx is not None:
            raise ValueError("ZStore multi-q prefetch cannot take q_idx")
        if face_layout:
            if single_q:
                return (t_i, int(q_idx), 0, 0), (1, 1, slots, self.g_tile), (1, 1, slots, self.g_tile)
            return (t_i, 0, 0, 0), (1, self.Q, slots, self.g_tile), (1, self.Q, slots, self.g_tile)
        if single_q:
            return (t_i, int(q_idx), 0, 0), (1, self.P, slots, self.g_tile), (1, 1, slots, self.g_tile)
        return (t_i, 0, 0, 0), (1, self.Q_pad, slots, self.g_tile), (1, self.Q, slots, self.g_tile)

    def open_read_prefetcher(
        self,
        *,
        single_q: bool = False,
        host_avail_bytes: float | None = None,
    ) -> bool:
        """Collectively probe & open double-buffered tile prefetcher.

        Returns ``True`` if contiguous async POSIX prefetch is active, ``False`` if
        synchronous fallback will be used (non-contiguous/filtered PHDF5 dataset,
        tight host RAM, or host-placed store).
        """
        if self.placement != 'disk' or self._closed:
            return False
        face_layout = getattr(self, '_read_layout', 'q') == 'face'
        single_q_b = bool(single_q)
        mode_key = (bool(face_layout), single_q_b)
        if self._tile_prefetcher is not None:
            if self._tile_pf_mode_key == mode_key:
                return True
            self.close_read_prefetcher()
        self.close_batch_prefetcher()
        if self._is_rank_local_disk:
            self._wait_async(agree=True)
            if host_avail_bytes is None:
                from common.gpu_utils import host_bytes_per_process
                avail = float(host_bytes_per_process(0.9))
            else:
                avail = float(host_avail_bytes)
            q_cnt = 1 if single_q_b else int(self.Q)
            n_loc = max(1, len(self.mesh.local_devices))
            tile_bytes = float(n_loc * q_cnt * self.n_batch * self.c * self.g_tile * 16)
            self._tile_prefetcher_probed = mode_key
            if 2.0 * tile_bytes > avail:
                return False
            coalesce_cap = min(256 * 1024 * 1024, max(1, int(avail // 2)))
            pf = self._zspill.open_tile_prefetcher(
                max_inflight=2, io_threads=4, coalesce_bytes=coalesce_cap,
            )
            self._tile_prefetcher = pf
            self._tile_pf_io = None
            self._tile_pf_mode_key = mode_key
            self._tile_pf_tokens = {}
            return True

        from file_io.slab_io import SlabIO
        self._seal_disk_for_posix_probe()
        if host_avail_bytes is None:
            from common.gpu_utils import host_bytes_per_process
            avail = float(host_bytes_per_process(0.9))
        else:
            avail = float(host_avail_bytes)
        slots = int(self.n_batch) * int(self.b)
        if face_layout:
            shard_shape = (1, 1 if single_q_b else int(self.Q), slots, int(self.g_tile))
            spec = P(None, None, _XY, None)
        else:
            shard_shape = (1, int(self.P) if single_q_b else int(self.Q_pad), slots, int(self.g_tile))
            spec = P(None, _XY, None, None)
        sio = SlabIO(self.path, mode='r', mesh=self.mesh)
        pf = sio.open_prefetch(
            'Z',
            partition_spec=spec,
            shard_shape=shard_shape,
            dtype=np.complex128,
            max_inflight=2,
            io_threads=4,
            host_avail_bytes=avail,
        )
        self._tile_prefetcher_probed = mode_key
        if not pf.is_contig:
            pf.close(suppress_error=True)
            sio.close()
            return False
        try:
            pf.__enter__()
        except BaseException:
            sio.close()
            raise
        self._tile_prefetcher = pf
        self._tile_pf_io = sio
        self._tile_pf_mode_key = mode_key
        self._tile_pf_tokens = {}
        return True

    def close_read_prefetcher(self, *, suppress_error: bool = False) -> None:
        """Drain & close the active ``SlabPrefetcher`` tile reader."""
        pf = self._tile_prefetcher
        sio = self._tile_pf_io
        self._tile_prefetcher = None
        self._tile_pf_io = None
        self._tile_pf_mode_key = None
        self._tile_pf_tokens.clear()
        self._tile_prefetcher_probed = None
        try:
            if pf is not None:
                pf.close(suppress_error=suppress_error)
        finally:
            if sio is not None:
                sio.close()

    @contextlib.contextmanager
    def read_prefetch_session(
        self,
        *,
        single_q: bool = False,
        host_avail_bytes: float | None = None,
    ):
        """Scoped ``SlabIO.open_prefetch`` double-buffered tile prefetcher with guaranteed cleanup."""
        active = self.open_read_prefetcher(
            single_q=single_q, host_avail_bytes=host_avail_bytes,
        )
        exc_seen = False
        try:
            yield active
        except BaseException:
            exc_seen = True
            raise
        finally:
            self.close_read_prefetcher(suppress_error=exc_seen)

    def prefetch_tile(self, t: int, *, q_idx: int | None = None) -> bool:
        """Schedule background read of tile ``(t, q_idx)`` via ``SlabPrefetcher``."""
        if self.placement != 'disk' or self._closed:
            return False
        single_q = q_idx is not None
        face_layout = getattr(self, '_read_layout', 'q') == 'face'
        mode_key = (bool(face_layout), bool(single_q))
        if self._tile_prefetcher is None:
            if self._tile_prefetcher_probed == mode_key:
                return False
            if not self.open_read_prefetcher(single_q=single_q):
                return False
        elif self._tile_pf_mode_key != mode_key:
            if not self.open_read_prefetcher(single_q=single_q):
                return False
        key = (int(t), None if q_idx is None else int(q_idx))
        if key in self._tile_pf_tokens:
            return True
        if self._is_rank_local_disk:
            self._tile_pf_tokens[key] = self._tile_prefetcher.submit_tile(
                key[0], q_idx=key[1],
            )
            return True
        off, sh, vsh = self._tile_slab_geom(
            key[0], key[1], face_layout=face_layout, single_q=single_q,
        )
        self._tile_pf_tokens[key] = self._tile_prefetcher.submit(off, sh, valid_shape=vsh)
        return True

    def open_batch_prefetcher(self, *, host_avail_bytes: float | None = None) -> bool:
        """Collectively prepare batch prefetching for Pass-2 ``accumulate=True``."""
        if self.placement != 'disk' or self._closed:
            return False
        if self._batch_prefetcher is not None:
            return True
        self.close_read_prefetcher()
        if self._is_rank_local_disk:
            self._wait_async(agree=True)
            self._batch_prefetcher = self._zspill
            self._batch_pf_tokens = {}
            return True
        from file_io.slab_io import SlabIO
        self._seal_disk_for_posix_probe()
        if host_avail_bytes is None:
            from common.gpu_utils import host_bytes_per_process
            avail = float(host_bytes_per_process(0.9))
        else:
            avail = float(host_avail_bytes)
        sio_r = SlabIO(self.path, mode='r', mesh=self.mesh)
        try:
            pf = sio_r.open_prefetch(
                'Z',
                partition_spec=P(None, None, _XY, None),
                shard_shape=(int(self.n_Gt), int(self.Q), int(self.b), int(self.g_tile)),
                dtype=np.complex128,
                max_inflight=1,
                io_threads=4,
                host_avail_bytes=avail,
            )
        finally:
            # Close read-only HDF5 handle BEFORE reopening SlabIO('a') so hdf5_owner
            # never sees concurrent read/write HDF5 handles; contig SlabPrefetcher uses
            # ONLY its own pure-POSIX O_RDONLY fd!
            sio_r.close()
        self._ensure_io('a')
        if not pf.is_contig:
            pf.close(suppress_error=True)
            return False
        pf.__enter__()
        self._batch_prefetcher = pf
        self._batch_pf_tokens = {}
        return True

    def close_batch_prefetcher(self, *, suppress_error: bool = False) -> None:
        """Drain & close the Pass-2 batch prefetcher."""
        pf = self._batch_prefetcher
        self._batch_prefetcher = None
        self._batch_pf_tokens.clear()
        if pf is not None and not self._is_rank_local_disk:
            pf.close(suppress_error=suppress_error)

    @contextlib.contextmanager
    def batch_prefetch_session(self, *, host_avail_bytes: float | None = None):
        """Scoped Pass-2 ``accumulate=True`` batch prefetcher with guaranteed cleanup."""
        active = self.open_batch_prefetcher(host_avail_bytes=host_avail_bytes)
        exc_seen = False
        try:
            yield active
        except BaseException:
            exc_seen = True
            raise
        finally:
            self.close_batch_prefetcher(suppress_error=exc_seen)

    def prefetch_batch(self, beta: int) -> bool:
        """Schedule background contiguous read/readahead of Pass-2 prior batch ``beta``."""
        if self.placement != 'disk' or self._batch_prefetcher is None or self._closed:
            return False
        beta_i = int(beta)
        if not (0 <= beta_i < self.n_batch):
            raise IndexError(f"ZStore batch beta={beta_i} out of range [0, {self.n_batch})")
        if self._is_rank_local_disk:
            self._zspill.prefetch_batch(beta_i)
            return True
        if beta_i in self._batch_pf_tokens:
            return True
        self._batch_pf_tokens[beta_i] = self._batch_prefetcher.submit(
            (0, 0, beta_i * self.b, 0),
            (self.n_Gt, self.Q, self.b, self.g_tile),
        )
        return True

    # -- write ------------------------------------------------------------
    def prepare_rows(self, rows: jax.Array, *, consume: bool = True):
        """GPU-tile ``(Q, b, n_Gt·g_tile)`` ahead of next-batch launch.

        - Host placement produces ``(n_Gt, Q, b, g_tile)`` (or pre-split strips).
        - Rank-local disk placement (Layout C) produces ``(Q, n_Gt, b, g_tile)``
          via a single 1<->2 swap (or ``<= 256 MiB`` pre-split strips along ``Q``
          or ``(Q, n_Gt)``) so both Pass 1/2 writes and 1-``q`` ``V_q`` reads are
          100% contiguous.

        Running this immediately after ``launch(beta)`` (with ``donate=consume``
        so peak HBM does not rise) queues the lightweight GPU transpose BEFORE
        ``launch(beta + 1)``, allowing ``write_batch(beta, tiled)`` to stream D2H
        with zero GPU kernels while ``launch(beta + 1)`` runs concurrently.
        """
        if (not self._uses_rank_local_slots) or getattr(rows, "ndim", 0) != 3:
            return rows
        from common.collectives import _double_buf_strip_cap, _pinned_burst_cap
        shard_elems = self.Q * self.c * self.n_Gt * self.g_tile
        shard_bytes = shard_elems * 16
        n_loc = max(1, len(self.mesh.local_devices))
        proc_cap_per_dev = max(16, _double_buf_strip_cap(_pinned_burst_cap()) // n_loc)
        strip_cap = max(16, min(self._stage_cap, proc_cap_per_dev))
        if self._is_rank_local_disk:
            if shard_bytes > strip_cap:
                max_elems = max(1, strip_cap // 16)
                q_elems = self.n_Gt * self.c * self.g_tile
                if q_elems <= max_elems and self.Q > 1:
                    q_step = max(1, min(self.Q, max_elems // max(1, q_elems)))
                    q_bounds = tuple(
                        (q0, min(self.Q, q0 + q_step))
                        for q0 in range(0, self.Q, q_step)
                    )
                    if 1 < len(q_bounds) <= 128:
                        return _tile_rows_qmajor_split_q(
                            self.mesh, self.Q, self.b, self.n_Gt, self.g_tile,
                            q_bounds, donate=bool(consume),
                        )(rows)
                atom_elems = self.c * self.g_tile
                if atom_elems <= max_elems and (self.Q * self.n_Gt) > 1:
                    gt_step = max(1, min(self.n_Gt, max_elems // max(1, atom_elems)))
                    gt_bounds = tuple(
                        (gt0, min(self.n_Gt, gt0 + gt_step))
                        for gt0 in range(0, self.n_Gt, gt_step)
                    )
                    if 1 < (self.Q * len(gt_bounds)) <= 128:
                        return _tile_rows_qmajor_split_gt(
                            self.mesh, self.Q, self.b, self.n_Gt, self.g_tile,
                            gt_bounds, donate=bool(consume),
                        )(rows)
            return _tile_rows_qmajor(
                self.mesh, self.Q, self.b, self.n_Gt, self.g_tile, donate=bool(consume),
            )(rows)
        if shard_bytes > strip_cap:
            max_elems = max(1, strip_cap // 16)
            gt_elems = self.Q * self.c * self.g_tile
            if gt_elems <= max_elems and self.n_Gt > 1:
                gt_step = max(1, min(self.n_Gt, max_elems // max(1, gt_elems)))
                bounds = tuple(
                    (gt0, min(self.n_Gt, gt0 + gt_step))
                    for gt0 in range(0, self.n_Gt, gt_step)
                )
                if 1 < len(bounds) <= 64:
                    return _tile_rows_split_gt(
                        self.mesh, self.Q, self.b, self.n_Gt, self.g_tile,
                        bounds, donate=bool(consume),
                    )(rows)
            cg_elems = self.c * self.g_tile
            if cg_elems <= max_elems and (self.n_Gt * self.Q) > 1:
                q_step = max(1, min(self.Q, max_elems // max(1, cg_elems)))
                q_bounds = tuple(
                    (q0, min(self.Q, q0 + q_step))
                    for q0 in range(0, self.Q, q_step)
                )
                if 1 < (self.n_Gt * len(q_bounds)) <= 64:
                    return _tile_rows_split_q(
                        self.mesh, self.Q, self.b, self.n_Gt, self.g_tile,
                        q_bounds, donate=bool(consume),
                    )(rows)
        return _tile_rows(
            self.mesh, self.Q, self.b, self.n_Gt, self.g_tile, donate=bool(consume),
        )(rows)

    def _write_rank_local_disk_strips(
        self,
        beta_i: int,
        strips_spec: list[tuple[jax.Array, int, tuple[int, ...]]],
        *,
        accumulate: bool,
        owned_strips: bool,
    ) -> None:
        """Double-buffered strip D2H (+ async POSIX pread/add for Pass 2) -> ``ZDiskSpill``."""
        from common.collectives import (
            _parallel_add_2d,
            _parallel_copy_2d,
            prefetch_small_shards_to_host_async,
        )

        zspill = self._zspill
        tok_cur = None
        try:
            if not accumulate:
                if strips_spec:
                    prefetch_small_shards_to_host_async(strips_spec[0][0])
                for idx_s, (st_arr, off_b, _sh) in enumerate(strips_spec):
                    if idx_s + 1 < len(strips_spec):
                        prefetch_small_shards_to_host_async(strips_spec[idx_s + 1][0])
                    for shard in st_arr.addressable_shards:
                        src_h = np.asarray(shard.data)
                        if (
                            getattr(shard.device, "platform", "cpu") != "cpu"
                            and src_h.dtype == np.complex128
                            and src_h.flags.c_contiguous
                            and src_h.flags.owndata
                        ):
                            dst_h = src_h
                        else:
                            dst_h = np.empty(src_h.shape, dtype=np.complex128, order="C")
                            if dst_h.size > 0:
                                _parallel_copy_2d(
                                    dst_h.reshape(-1, self.g_tile),
                                    src_h.reshape(-1, self.g_tile),
                                )
                        zspill.put_batch_strip_async(beta_i, shard.device, off_b, dst_h)
                    if owned_strips:
                        _safe_delete_array(st_arr)
                return

            # Pass 2 (accumulate=True): double-buffer pread(strip i+1) & D2H(strip i+1)
            # + rolling WILLNEED(strip i+2, <= 512 MiB) behind host _parallel_add_2d(i)
            # + async pwrite(i) (0 B extra GPU HBM).
            if strips_spec:
                prefetch_small_shards_to_host_async(strips_spec[0][0])
                tok_cur = zspill.submit_read_batch_strip(
                    beta_i, None, strips_spec[0][1], strips_spec[0][2],
                )
                if len(strips_spec) > 1:
                    s1_nb = int(math.prod(strips_spec[1][2])) * zspill.itemsize
                    zspill.advise_batch_strip_willneed(beta_i, strips_spec[1][1], s1_nb)
            for idx_s, (st_arr, off_b, _sh) in enumerate(strips_spec):
                if getattr(zspill, "_worker_err", None) is not None:
                    break
                tok_nxt = None
                if idx_s + 1 < len(strips_spec):
                    prefetch_small_shards_to_host_async(strips_spec[idx_s + 1][0])
                    tok_nxt = zspill.submit_read_batch_strip(
                        beta_i, None, strips_spec[idx_s + 1][1], strips_spec[idx_s + 1][2],
                    )
                if idx_s + 2 < len(strips_spec):
                    s2_nb = int(math.prod(strips_spec[idx_s + 2][2])) * zspill.itemsize
                    zspill.advise_batch_strip_willneed(beta_i, strips_spec[idx_s + 2][1], s2_nb)
                prev_map = zspill.finish_read_batch_strip(
                    tok_cur, agree=False, raise_err=False,
                )
                tok_cur = tok_nxt
                if getattr(zspill, "_worker_err", None) is not None:
                    # Abort cleanly without adding/writing uninitialized prev_buf garbage;
                    # sticky _worker_err is surfaced collectively via agree_io_error at sync().
                    break
                for shard in st_arr.addressable_shards:
                    inc_h = np.asarray(shard.data)
                    prev_buf = prev_map[shard.device]
                    if prev_buf.size > 0:
                        _parallel_add_2d(
                            prev_buf.reshape(-1, self.g_tile),
                            inc_h.reshape(-1, self.g_tile),
                        )
                    zspill.put_batch_strip_async(beta_i, shard.device, off_b, prev_buf)
                if owned_strips:
                    _safe_delete_array(st_arr)
        finally:
            if tok_cur is not None:
                zspill.finish_read_batch_strip(tok_cur, agree=False, raise_err=False)
            if owned_strips:
                for st_arr, _, _ in strips_spec:
                    _safe_delete_array(st_arr)

    def _write_rank_local_disk_stream_4d(
        self,
        beta_i: int,
        tiled_4d: jax.Array,
        *,
        accumulate: bool,
    ) -> None:
        """Bounded strip fallback for an un-split Layout-C 4D ``(Q, n_Gt, b, g_tile)`` array -> ``ZDiskSpill``."""
        from common.collectives import _parallel_add_2d, _strip_schedule

        zspill = self._zspill
        strip_cap = max(16, min(self._stage_cap, _DEFAULT_ZSTORE_ASYNC_STAGE_BYTES))
        max_elems = max(1, strip_cap // 16)
        q_elems = self.n_Gt * self.c * self.g_tile
        atom_elems = self.c * self.g_tile
        i0_zero = np.int32(0)

        def _commit_one(dev, off_b: int, arr: np.ndarray) -> None:
            if not accumulate:
                if (
                    getattr(dev, "platform", "cpu") != "cpu"
                    and arr.dtype == np.complex128
                    and arr.flags.c_contiguous
                    and arr.flags.owndata
                ):
                    zspill.put_batch_strip_async(beta_i, dev, off_b, arr)
                else:
                    zspill.put_batch_strip_async(
                        beta_i, dev, off_b, np.array(arr, dtype=np.complex128, copy=True, order="C"),
                    )
                return
            if getattr(zspill, "_worker_err", None) is not None:
                return
            tok = zspill.submit_read_batch_strip(beta_i, dev, off_b, arr.shape)
            prev = zspill.finish_read_batch_strip(tok, agree=False, raise_err=False)
            if getattr(zspill, "_worker_err", None) is not None:
                return
            if prev.size > 0:
                if prev.ndim >= 2:
                    _parallel_add_2d(prev.reshape(-1, prev.shape[-1]), arr.reshape(-1, arr.shape[-1]))
                else:
                    prev += arr
            zspill.put_batch_strip_async(beta_i, dev, off_b, prev)

        for shard in tiled_4d.addressable_shards:
            dev = shard.device
            data = shard.data
            is_jax = isinstance(data, jax.Array)
            if q_elems <= max_elems:
                q_step = max(1, min(self.Q, max_elems // max(1, q_elems)))
                slice_fn = _zstore_slice_4d_fn(q_step, self.n_Gt, self.c, self.g_tile) if is_jax else None
                for src_q0, keep_from, dst_q0 in _strip_schedule(self.Q, q_step):
                    if is_jax:
                        sub = slice_fn(data, np.int32(src_q0), i0_zero, i0_zero, i0_zero)
                        try:
                            arr = np.asarray(sub)
                        finally:
                            _safe_delete_array(sub)
                    else:
                        arr = np.asarray(data[src_q0:src_q0 + q_step])
                    if keep_from > 0:
                        arr = arr[keep_from:]
                    _commit_one(dev, dst_q0 * zspill.q_slab_bytes, arr)
                continue
            if atom_elems <= max_elems:
                gt_step = max(1, min(self.n_Gt, max_elems // max(1, atom_elems)))
                gt_sched = _strip_schedule(self.n_Gt, gt_step)
                slice_fn = _zstore_slice_4d_fn(1, gt_step, self.c, self.g_tile) if is_jax else None
                for q0 in range(self.Q):
                    q0_i32 = np.int32(q0)
                    q_base = q0 * zspill.q_slab_bytes
                    for src_gt0, keep_from, dst_gt0 in gt_sched:
                        if is_jax:
                            sub = slice_fn(data, q0_i32, np.int32(src_gt0), i0_zero, i0_zero)
                            try:
                                arr = np.asarray(sub)[0]
                            finally:
                                _safe_delete_array(sub)
                        else:
                            arr = np.asarray(data[q0, src_gt0:src_gt0 + gt_step])
                        if keep_from > 0:
                            arr = arr[keep_from:]
                        _commit_one(dev, q_base + dst_gt0 * zspill.atom_bytes, arr)
                continue
            g_step = max(1, min(self.g_tile, max_elems))
            c_step = max(1, min(self.c, max_elems // max(1, g_step)))
            c_sched = _strip_schedule(self.c, c_step)
            g_sched = _strip_schedule(self.g_tile, g_step)
            slice_fn = _zstore_slice_4d_fn(1, 1, c_step, g_step) if is_jax else None
            for q0 in range(self.Q):
                q0_i32 = np.int32(q0)
                q_base = q0 * zspill.q_slab_bytes
                for gt0 in range(self.n_Gt):
                    gt0_i32 = np.int32(gt0)
                    atom_base = q_base + gt0 * zspill.atom_bytes
                    for src_c0, keep_c, dst_c0 in c_sched:
                        c0_i32 = np.int32(src_c0)
                        for src_g0, keep_g, dst_g0 in g_sched:
                            if is_jax:
                                sub = slice_fn(data, q0_i32, gt0_i32, c0_i32, np.int32(src_g0))
                                try:
                                    arr = np.asarray(sub)[0, 0]
                                finally:
                                    _safe_delete_array(sub)
                            else:
                                arr = np.asarray(
                                    data[q0, gt0, src_c0:src_c0 + c_step, src_g0:src_g0 + g_step]
                                )
                            if keep_c > 0 or keep_g > 0:
                                arr = arr[keep_c:, keep_g:]
                            cn, gn_g = int(arr.shape[0]), int(arr.shape[1])
                            if gn_g == self.g_tile and dst_g0 == 0:
                                off_b = atom_base + dst_c0 * self.g_tile * 16
                                _commit_one(dev, off_b, arr)
                            else:
                                for ic in range(cn):
                                    off_b = atom_base + ((dst_c0 + ic) * self.g_tile + dst_g0) * 16
                                    _commit_one(dev, off_b, arr[ic])

    def _write_batch_rank_local_disk(
        self,
        beta_i: int,
        rows,
        *,
        accumulate: bool,
        consume_rows: bool,
    ) -> None:
        """Write or accumulate one μ-batch into rank-local contiguous Layout-C :class:`ZDiskSpill`."""
        zspill = self._zspill
        prepared = rows
        created_here = False
        try:
            if not isinstance(rows, tuple) and getattr(rows, "ndim", 0) == 3:
                prepared = self.prepare_rows(rows, consume=consume_rows)
                created_here = True
            owned = bool(created_here or consume_rows)

            if isinstance(prepared, tuple):
                strips_spec: list[tuple[jax.Array, int, tuple[int, ...]]] = []
                if (
                    prepared
                    and sum(int(s.shape[0]) for s in prepared) == self.Q
                    and all(int(s.shape[1]) == self.n_Gt for s in prepared)
                ):
                    q0 = 0
                    for st_arr in prepared:
                        qn = int(st_arr.shape[0])
                        strips_spec.append(
                            (st_arr, q0 * zspill.q_slab_bytes, (qn, self.n_Gt, self.c, self.g_tile))
                        )
                        q0 += qn
                else:
                    q0 = 0
                    gt0 = 0
                    for st_arr in prepared:
                        gn = int(st_arr.shape[1])
                        off_b = q0 * zspill.q_slab_bytes + gt0 * zspill.atom_bytes
                        strips_spec.append(
                            (st_arr, off_b, (1, gn, self.c, self.g_tile))
                        )
                        gt0 += gn
                        if gt0 >= self.n_Gt:
                            gt0 = 0
                            q0 += 1
                self._write_rank_local_disk_strips(
                    beta_i, strips_spec, accumulate=accumulate, owned_strips=owned,
                )
            else:
                shard_elems = self.Q * self.n_Gt * self.c * self.g_tile
                n_loc = max(1, len(self.mesh.local_devices))
                strip_cap = max(16, min(self._stage_cap, _DEFAULT_ZSTORE_ASYNC_STAGE_BYTES))
                if n_loc * shard_elems * 16 <= strip_cap:
                    self._write_rank_local_disk_strips(
                        beta_i,
                        [(prepared, 0, (self.Q, self.n_Gt, self.c, self.g_tile))],
                        accumulate=accumulate,
                        owned_strips=owned,
                    )
                else:
                    self._write_rank_local_disk_stream_4d(
                        beta_i, prepared, accumulate=accumulate,
                    )
                    if owned:
                        _safe_delete_array(prepared)
        finally:
            if created_here or consume_rows:
                if isinstance(prepared, tuple):
                    for st_arr in prepared:
                        _safe_delete_array(st_arr)
                else:
                    _safe_delete_array(prepared)
            if consume_rows and prepared is not rows:
                if isinstance(rows, tuple):
                    for st_arr in rows:
                        _safe_delete_array(st_arr)
                else:
                    _safe_delete_array(rows)
        if accumulate:
            self.bytes_read += self.Q * self.b * self.n_Gt * self.g_tile * 16

    def write_batch(self, beta: int, rows: jax.Array, *,
                    accumulate: bool = False, consume_rows: bool = False) -> None:
        """``rows (Q, b, n_Gt·G_tile)`` (or pre-tiled ``(n_Gt, Q, b, G_tile)`` / strips) for batch ``beta``.

        When ``accumulate=True`` (Tier-3 multi-pass streaming), adds ``rows``
        into the existing batch slab in place (host ``+=`` or disk
        ``sync_writes -> read_slab/SlabPrefetcher -> add -> write_slab``).

        With ``async_write=True``, at most ONE batch is ever in flight on the
        dedicated writer thread, reusing ONE host staging buffer capped at
        ``<= async_stage_bytes <= 512 MiB``.  When ``consume_rows=True``,
        releases ``rows`` as soon as it is staged or committed.
        """
        self._wait_async(drain_zspill=False)
        t0 = time.perf_counter()
        beta_i = int(beta)
        acc_b = bool(accumulate)
        consume_b = bool(consume_rows)
        if self.placement == 'disk':
            self.close_read_prefetcher()
            if not acc_b:
                self.close_batch_prefetcher()
            if self._is_rank_local_disk:
                self._write_batch_rank_local_disk(
                    beta_i, rows, accumulate=acc_b, consume_rows=consume_b,
                )
                self.bytes_written += self.Q * self.b * self.n_Gt * self.g_tile * 16
                self.t_write += time.perf_counter() - t0
                return
            self._ensure_io('a')
        if self.placement == 'host':
            # Bomb #8 fix: transpose (Q, b, n_Gt*g_tile) -> (n_Gt, Q, b, g_tile) ON GPU
            # BEFORE D2H so host staging receives contiguous (n_Gt, Q, c, g_tile) blocks
            # with ZERO cache-thrashing CPU 4-D transpose!  Accept pre-tiled 4D arrays or
            # pre-split <=512 MiB strip tuples from prepare_rows() so lookahead loops
            # enqueue zero GPU kernels behind beta+1.
            if isinstance(rows, tuple):
                from common.collectives import (
                    _parallel_copy_2d,
                    prefetch_small_shards_to_host_async,
                )
                strips = rows
                try:
                    if strips:
                        prefetch_small_shards_to_host_async(strips[0])
                    if (
                        strips
                        and sum(int(s.shape[0]) for s in strips) == self.n_Gt
                        and all(int(s.shape[1]) == self.Q for s in strips)
                    ):
                        gt0 = 0
                        for idx_s, st_arr in enumerate(strips):
                            if idx_s + 1 < len(strips):
                                prefetch_small_shards_to_host_async(strips[idx_s + 1])
                            gn = int(st_arr.shape[0])
                            for shard in st_arr.addressable_shards:
                                arr = np.asarray(shard.data)
                                dst = self._host[shard.device.id]
                                if acc_b:
                                    dst[gt0:gt0 + gn, :, beta_i] += arr
                                elif arr.nbytes >= 32 * 1024 * 1024 and self.c > 1:
                                    for ig in range(gn):
                                        for iq in range(self.Q):
                                            _parallel_copy_2d(
                                                dst[gt0 + ig, iq, beta_i], arr[ig, iq]
                                            )
                                else:
                                    dst[gt0:gt0 + gn, :, beta_i] = arr
                            if consume_b:
                                _safe_delete_array(st_arr)
                            gt0 += gn
                    else:
                        gt0 = 0
                        q0 = 0
                        for idx_s, st_arr in enumerate(strips):
                            if idx_s + 1 < len(strips):
                                prefetch_small_shards_to_host_async(strips[idx_s + 1])
                            qn = int(st_arr.shape[1])
                            for shard in st_arr.addressable_shards:
                                arr = np.asarray(shard.data)[0]
                                dst = self._host[shard.device.id]
                                if acc_b:
                                    dst[gt0, q0:q0 + qn, beta_i] += arr
                                elif arr.nbytes >= 32 * 1024 * 1024 and self.c > 1:
                                    for iq in range(qn):
                                        _parallel_copy_2d(
                                            dst[gt0, q0 + iq, beta_i], arr[iq]
                                        )
                                else:
                                    dst[gt0, q0:q0 + qn, beta_i] = arr
                            if consume_b:
                                _safe_delete_array(st_arr)
                            q0 += qn
                            if q0 >= self.Q:
                                q0 = 0
                                gt0 += 1
                finally:
                    if consume_b:
                        for st_arr in strips:
                            _safe_delete_array(st_arr)
                self.bytes_written += self.Q * self.b * self.n_Gt * self.g_tile * 16
                self.t_write += time.perf_counter() - t0
                return
            from common.collectives import _parallel_copy_2d

            pre_tiled = getattr(rows, "ndim", 0) == 4
            tiled = None
            try:
                if pre_tiled:
                    tiled = rows
                else:
                    tiled = _tile_rows(
                        self.mesh, self.Q, self.b, self.n_Gt, self.g_tile, donate=consume_b,
                    )(rows)
                shards = list(tiled.addressable_shards)
                shard_elems = self.Q * self.c * self.n_Gt * self.g_tile
                total_local_bytes = len(shards) * shard_elems * 16
                if (not self.async_write_enabled) or not shards:
                    if total_local_bytes > self._stage_cap and shards:
                        for shard in shards:
                            self._commit_host_stream_shard_tiled(
                                shard.device.id, shard.data, beta_i, acc_b
                            )
                    else:
                        for shard in shards:
                            d = np.asarray(shard.data)
                            if acc_b:
                                self._host[shard.device.id][:, :, beta_i] += d
                            else:
                                self._host[shard.device.id][:, :, beta_i] = d
                elif total_local_bytes <= self._stage_cap:
                    buf = self._ensure_stage_buf(len(shards) * shard_elems).reshape(
                        len(shards), self.n_Gt, self.Q, self.c, self.g_tile
                    )
                    dev_ids = tuple(shard.device.id for shard in shards)
                    n_rows_2d = self.n_Gt * self.Q
                    for i_sh, shard in enumerate(shards):
                        _parallel_copy_2d(
                            buf[i_sh].reshape(n_rows_2d, -1),
                            np.asarray(shard.data).reshape(n_rows_2d, -1),
                        )
                    if not pre_tiled or consume_b:
                        _safe_delete_array(tiled)
                    tiled = None

                    def _host_staged_worker(_buf=buf, _dev_ids=dev_ids, _beta=beta_i, _acc=acc_b):
                        for i_sh, dev_id in enumerate(_dev_ids):
                            if _acc:
                                self._host[dev_id][:, :, _beta] += _buf[i_sh]
                            else:
                                self._host[dev_id][:, :, _beta] = _buf[i_sh]

                    self._pending_future = self._writer_exec.submit(_host_staged_worker)
                else:
                    # Batch exceeds _stage_cap (512 MiB): stream GPU-transposed strips on the
                    # calling thread so zstore-write never executes JAX ops concurrently.
                    for shard in shards:
                        self._commit_host_stream_shard_tiled(
                            shard.device.id, shard.data, beta_i, acc_b
                        )
            finally:
                if tiled is not None and (not pre_tiled or consume_b):
                    _safe_delete_array(tiled)
                if consume_b and not pre_tiled:
                    _safe_delete_array(rows)
        else:
            if acc_b:
                prev = None
                tiled = None
                try:
                    self._io.sync_writes()
                    if self._batch_prefetcher is not None:
                        tok = self._batch_pf_tokens.pop(beta_i, None)
                        if tok is None:
                            tok = self._batch_prefetcher.submit(
                                (0, 0, beta_i * self.b, 0),
                                (self.n_Gt, self.Q, self.b, self.g_tile),
                            )
                        prev = self._batch_prefetcher.get(tok)
                    else:
                        prev = self._io.read_slab(
                            'Z',
                            shape=(self.n_Gt, self.Q, self.b, self.g_tile),
                            offset=(0, 0, beta_i * self.b, 0),
                            mesh=self.mesh,
                            partition_spec=P(None, None, _XY, None),
                        )
                    tiled = _tile_rows_add(
                        self.mesh, self.Q, self.b, self.n_Gt, self.g_tile)(prev, rows)
                    prev = None  # donated to _tile_rows_add
                    self.bytes_read += self.Q * self.b * self.n_Gt * self.g_tile * 16
                    self._io.write_slab('Z', tiled, offset=(0, 0, beta_i * self.b, 0))
                    jax.block_until_ready(tiled)
                    if self._batch_prefetcher is not None:
                        # Flush main-thread MPI-IO write before caller schedules next POSIX batch read.
                        self._io.sync_writes()
                finally:
                    _safe_delete_array(prev)
                    _safe_delete_array(tiled)
                    if consume_b:
                        _safe_delete_array(rows)
            elif self._is_ffi_disk:
                # _FfiBackend owns its own async _dispatcher thread: run _tile_rows and
                # write_slab on the calling thread in deterministic cross-rank order to
                # eliminate AB-BA NCCL/MPI-IO races, keeping tiled alive until _wait_async.
                tiled = None
                try:
                    tiled = _tile_rows(
                        self.mesh, self.Q, self.b, self.n_Gt, self.g_tile, donate=consume_b,
                    )(rows)
                    if consume_b and tiled is not rows and not rows.is_deleted():
                        jax.block_until_ready(tiled)
                        _safe_delete_array(rows)
                    self._io.write_slab('Z', tiled, offset=(0, 0, beta_i * self.b, 0))
                    if not self.async_write_enabled:
                        self._io.sync_writes()
                        _safe_delete_array(tiled)
                        tiled = None
                    else:
                        self._prev_ffi_tiled = tiled
                        tiled = None
                finally:
                    if tiled is not None:
                        _safe_delete_array(tiled)
                    if consume_b:
                        _safe_delete_array(rows)
            else:
                # Serial CPU SlabIO fallback: ALWAYS write synchronously on the main thread
                # (ZERO off-thread SlabIO.write_slab calls!).
                tiled = None
                try:
                    tiled = _tile_rows(
                        self.mesh, self.Q, self.b, self.n_Gt, self.g_tile, donate=consume_b,
                    )(rows)
                    if consume_b and tiled is not rows and not rows.is_deleted():
                        jax.block_until_ready(tiled)
                        _safe_delete_array(rows)
                    if not self.async_write_enabled:
                        self._io.write_slab('Z', tiled, offset=(0, 0, beta_i * self.b, 0))
                        jax.block_until_ready(tiled)
                    else:
                        uniq_shards = []
                        seen_mu = set()
                        for shard in tiled.addressable_shards:
                            mu0 = int(shard.index[2].start or 0)
                            if mu0 in seen_mu:
                                continue
                            seen_mu.add(mu0)
                            uniq_shards.append((mu0, shard))
                        shard_elems = self.Q * self.c * self.n_Gt * self.g_tile
                        total_local_bytes = len(uniq_shards) * shard_elems * 16
                        if not uniq_shards:
                            pass
                        elif total_local_bytes <= self._stage_cap:
                            base_off = beta_i * self.b
                            for mu0, shard in uniq_shards:
                                self._io.write_slab(
                                    'Z', np.asarray(shard.data),
                                    offset=(0, 0, base_off + mu0, 0),
                                )
                        else:
                            for mu0, shard in uniq_shards:
                                self._commit_serial_disk_shard(mu0, shard.data, beta_i)
                finally:
                    if tiled is not None:
                        _safe_delete_array(tiled)
                    if consume_b:
                        _safe_delete_array(rows)
        self.bytes_written += self.Q * self.b * self.n_Gt * self.g_tile * 16
        self.t_write += time.perf_counter() - t0

    def sync(self) -> None:
        """Drain this store's queued (asynchronous) writes.

        Two PHDF5 stores writing at once put two SlabIO worker threads'
        collective MPI-IO on the wire together, in an order no rank agrees on;
        a multi-channel fit drains each store before the next one writes.
        """
        self._wait_async(agree=True)
        if (not self._is_rank_local_disk) and self.placement == 'disk' and self._io is not None:
            self._io.sync_writes()

    # -- read -------------------------------------------------------------
    def read_tile(self, t: int, *, q_idx: int | None = None) -> jax.Array:
        """G tile ``t``, q-local or directly on the face (``self._read_layout``).

        When ``q_idx`` is provided, reads only the single ``q`` row
        ``q_idx`` (shape ``(1, mu_pad, g_tile)`` in face layout or
        ``(P, mu_pad, g_tile)`` in q-local layout).
        """
        self._wait_async(drain_zspill=False)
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
        if self._is_rank_local_disk:
            nc = self.n_batch * self.c
            pf = self._tile_prefetcher
            if pf is not None and self._tile_pf_mode_key == (face_layout, single_q):
                key = (t, q_i if single_q else None)
                tok = self._tile_pf_tokens.pop(key, None)
                if tok is None:
                    tok = pf.submit_tile(key[0], q_idx=key[1])
                tiles_raw = pf.get_tile(tok, agree=True)
                self._posix_tiles_read += 1
            else:
                tiles_raw = self._zspill.read_tile_host(
                    t, q_idx=(q_i if single_q else None), agree=True,
                )
                self._slabio_tiles_read += 1
            tiles_loc = {
                dev: tiles_raw[dev].reshape(q_count, nc, self.g_tile)
                for dev in self.mesh.local_devices
            }
            local = _host_tile_to_device(
                self.mesh, P(None, _XY, None), (q_count, self.P * nc, self.g_tile),
                tiles_loc)
            out = move(local)
            del local
        elif self.placement == 'disk':
            pf = self._tile_prefetcher
            if pf is not None and self._tile_pf_mode_key == (face_layout, single_q):
                key = (t, q_i if single_q else None)
                tok = self._tile_pf_tokens.pop(key, None)
                if tok is None:
                    off, sh, vsh = self._tile_slab_geom(
                        key[0], key[1], face_layout=face_layout, single_q=single_q,
                    )
                    tok = pf.submit(off, sh, valid_shape=vsh)
                raw = pf.get(tok)
                self._posix_tiles_read += 1
            else:
                self._ensure_io('r')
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
                self._slabio_tiles_read += 1
            out = move(raw)
            del raw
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
            del local
        # Store slot order → packed centroid order (a prefix for contiguous
        # batches, a gather for orbit batches).
        from common.collectives import device_put_process_local_cached
        src_pfs = (self._face_host_pfs if (face_layout and self._uses_rank_local_slots)
                   else self._pfs)
        pfs = device_put_process_local_cached(src_pfs, NamedSharding(self.mesh, P()))
        out = pack(out, pfs)
        # Not blocked: the caller prefetches tile t+1 behind tile t's work.
        self.bytes_read += q_count * self.mu_pad * self.g_tile * 16
        self.t_read += time.perf_counter() - t0
        return out

    def close(self, *, collective: bool = True, suppress_error: bool = False) -> None:
        if self._closed:
            return
        self._closed = True
        write_err = None
        try:
            self._wait_async(drain_zspill=False)
        except BaseException as exc:
            write_err = exc
        finally:
            try:
                self.close_read_prefetcher(suppress_error=True)
            finally:
                self.close_batch_prefetcher(suppress_error=True)
            if self._exec_finalizer is not None:
                self._exec_finalizer.detach()
                self._exec_finalizer = None
            if self._is_rank_local_disk:
                zspill = self._zspill
                self._zspill = None
                # ZDiskSpill owns the write lane and shuts it down in zspill.close().
                self._writer_exec = None
                try:
                    if zspill is not None:
                        zspill.close(
                            suppress_error=bool(
                                suppress_error or write_err is not None or zspill._err_surfaced
                            ),
                            agree=False,
                        )
                except BaseException as exc:
                    if write_err is None:
                        write_err = exc
                finally:
                    self._stage_buf = None
            else:
                if self._writer_exec is not None:
                    self._writer_exec.shutdown(wait=True)
                    self._writer_exec = None
                self._stage_buf = None
                if self.placement == 'host':
                    self._host.clear()
                else:
                    if self._io is not None:
                        io = self._io
                        self._io = None
                        abort_err = write_err
                        if abort_err is None and (suppress_error or not collective):
                            abort_err = RuntimeError("ZStore aborted before close")
                        if abort_err is not None:
                            io._context_error = abort_err
                            if getattr(io, "_backend", None) is not None:
                                io._backend._context_error = abort_err
                        try:
                            io.close()
                        except BaseException as exc:
                            if write_err is None:
                                write_err = exc
                    elif collective:
                        from common.collectives import barrier
                        barrier("zstore_posix_close_unlink")
                    if jax.process_index() == 0:
                        try:
                            os.unlink(self.path)
                        except OSError:
                            pass
        if write_err is not None and not suppress_error:
            raise write_err

    def receipt(self) -> str:
        pl = (f"{self.placement}({self._disk_backend})"
              if self.placement == 'disk' else self.placement)
        return (f"  Z store: placement={pl}, μ-owned rows, "
                f"(Q={self.Q}, μ={self.mu_pad}, "
                f"N_G={self.n_G}) as {self.n_Gt} tiles x {self.g_tile}, "
                f"{self.n_batch} batches of {self.b}; written "
                f"{self.bytes_written / 1e9:.2f} GB in {self.t_write:.2f} s, "
                f"read {self.bytes_read / 1e9:.2f} GB in {self.t_read:.2f} s "
                f"(global volumes)")


@lru_cache(maxsize=64)
def _zstore_slice_4d_fn(s0: int, s1: int, s2: int, s3: int):
    """Cached 4-D ``jax.lax.dynamic_slice`` kernel (1 compile per constant strip shape)."""
    sizes = (int(s0), int(s1), int(s2), int(s3))

    @jax.jit
    def _fn(arr, i0, i1, i2, i3):
        return jax.lax.dynamic_slice(arr, (i0, i1, i2, i3), sizes)

    return _fn


def _tile_rows_split_gt(mesh, Q, b, n_Gt, g_tile, bounds, *, donate: bool = False):
    """Fused GPU transpose + split along ``n_Gt`` into ``<= 512 MiB`` strips (donating ``rows``)."""
    donate_b = bool(donate)
    bounds_t = tuple((int(s0), int(s1)) for s0, s1 in bounds)
    key = ('tile_rows_split_gt', _mesh_id(mesh), Q, b, n_Gt, g_tile, bounds_t, donate_b)
    fn = _kernel_cache.get(key)
    if fn is None:
        out_specs = tuple(P(None, None, _XY, None) for _ in bounds_t)

        @partial(shard_map, mesh=mesh, in_specs=(P(None, _XY, None),),
                 out_specs=out_specs, check_vma=False)
        def _f(r):
            q, c, _ = r.shape
            tiled = jnp.transpose(r.reshape(q, c, n_Gt, g_tile), (2, 0, 1, 3))
            return tuple(tiled[s0:s1] for s0, s1 in bounds_t)

        fn = jax.jit(_f, donate_argnums=(0,)) if donate_b else jax.jit(_f)
        _kernel_cache[key] = fn
    return fn


def _tile_rows_split_q(mesh, Q, b, n_Gt, g_tile, q_bounds, *, donate: bool = False):
    """Fused GPU transpose + split along ``(n_Gt, Q)`` into ``<= 512 MiB`` strips (donating ``rows``)."""
    donate_b = bool(donate)
    qb_t = tuple((int(s0), int(s1)) for s0, s1 in q_bounds)
    n_strips = int(n_Gt) * len(qb_t)
    key = ('tile_rows_split_q', _mesh_id(mesh), Q, b, n_Gt, g_tile, qb_t, donate_b)
    fn = _kernel_cache.get(key)
    if fn is None:
        out_specs = tuple(P(None, None, _XY, None) for _ in range(n_strips))

        @partial(shard_map, mesh=mesh, in_specs=(P(None, _XY, None),),
                 out_specs=out_specs, check_vma=False)
        def _f(r):
            q, c, _ = r.shape
            tiled = jnp.transpose(r.reshape(q, c, n_Gt, g_tile), (2, 0, 1, 3))
            return tuple(
                tiled[gt0:gt0 + 1, q0:q1]
                for gt0 in range(n_Gt)
                for q0, q1 in qb_t
            )

        fn = jax.jit(_f, donate_argnums=(0,)) if donate_b else jax.jit(_f)
        _kernel_cache[key] = fn
    return fn


def _tile_rows_qmajor(mesh, Q, b, n_Gt, g_tile, *, donate: bool = False):
    """Layout-C 1<->2 swap: ``(Q, b, n_Gt·G_tile)`` μ-sharded → ``(Q, n_Gt, b, G_tile)``."""
    donate_b = bool(donate)
    key = ('tile_rows_qmajor', _mesh_id(mesh), Q, b, n_Gt, g_tile, donate_b)
    fn = _kernel_cache.get(key)
    if fn is None:
        @partial(shard_map, mesh=mesh, in_specs=(P(None, _XY, None),),
                 out_specs=P(None, None, _XY, None), check_vma=False)
        def _f(r):
            q, c, _ = r.shape
            return jnp.transpose(r.reshape(q, c, n_Gt, g_tile), (0, 2, 1, 3))
        fn = jax.jit(_f, donate_argnums=(0,)) if donate_b else jax.jit(_f)
        _kernel_cache[key] = fn
    return fn


def _tile_rows_qmajor_split_q(mesh, Q, b, n_Gt, g_tile, q_bounds, *, donate: bool = False):
    """Fused Layout-C GPU 1<->2 swap + split along ``Q`` into ``<= 256 MiB`` strips."""
    donate_b = bool(donate)
    qb_t = tuple((int(s0), int(s1)) for s0, s1 in q_bounds)
    key = ('tile_rows_qmajor_split_q', _mesh_id(mesh), Q, b, n_Gt, g_tile, qb_t, donate_b)
    fn = _kernel_cache.get(key)
    if fn is None:
        out_specs = tuple(P(None, None, _XY, None) for _ in qb_t)

        @partial(shard_map, mesh=mesh, in_specs=(P(None, _XY, None),),
                 out_specs=out_specs, check_vma=False)
        def _f(r):
            q, c, _ = r.shape
            tiled = jnp.transpose(r.reshape(q, c, n_Gt, g_tile), (0, 2, 1, 3))
            return tuple(tiled[q0:q1] for q0, q1 in qb_t)

        fn = jax.jit(_f, donate_argnums=(0,)) if donate_b else jax.jit(_f)
        _kernel_cache[key] = fn
    return fn


def _tile_rows_qmajor_split_gt(mesh, Q, b, n_Gt, g_tile, gt_bounds, *, donate: bool = False):
    """Fused Layout-C GPU 1<->2 swap + split along ``(Q, n_Gt)`` into ``<= 256 MiB`` strips."""
    donate_b = bool(donate)
    gb_t = tuple((int(s0), int(s1)) for s0, s1 in gt_bounds)
    n_strips = int(Q) * len(gb_t)
    key = ('tile_rows_qmajor_split_gt', _mesh_id(mesh), Q, b, n_Gt, g_tile, gb_t, donate_b)
    fn = _kernel_cache.get(key)
    if fn is None:
        out_specs = tuple(P(None, None, _XY, None) for _ in range(n_strips))

        @partial(shard_map, mesh=mesh, in_specs=(P(None, _XY, None),),
                 out_specs=out_specs, check_vma=False)
        def _f(r):
            q, c, _ = r.shape
            tiled = jnp.transpose(r.reshape(q, c, n_Gt, g_tile), (0, 2, 1, 3))
            return tuple(
                tiled[q0:q0 + 1, gt0:gt1]
                for q0 in range(Q)
                for gt0, gt1 in gb_t
            )

        fn = jax.jit(_f, donate_argnums=(0,)) if donate_b else jax.jit(_f)
        _kernel_cache[key] = fn
    return fn


def _tile_rows(mesh, Q, b, n_Gt, g_tile, *, donate: bool = False):
    """``(Q, b, n_Gt·G_tile)`` μ-sharded → ``(n_Gt, Q, b, G_tile)`` μ-sharded (local)."""
    donate_b = bool(donate)
    key = ('tile_rows', _mesh_id(mesh), Q, b, n_Gt, g_tile, donate_b)
    fn = _kernel_cache.get(key)
    if fn is None:
        @partial(shard_map, mesh=mesh, in_specs=(P(None, _XY, None),),
                 out_specs=P(None, None, _XY, None), check_vma=False)
        def _f(r):
            q, c, _ = r.shape
            return jnp.transpose(r.reshape(q, c, n_Gt, g_tile), (2, 0, 1, 3))
        fn = jax.jit(_f, donate_argnums=(0,)) if donate_b else jax.jit(_f)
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


def _allow_2gemm_1q_headroom(one_q_m: int | float, eff_room_1q: int | float) -> bool:
    """True when 1-q 2-GEMM finalize (``~3.5*M`` live HBM) fits within ``0.85 * eff_room_1q``.

    Shared between :meth:`ZetaG.precompile_contract_v_ahead` and
    :meth:`ZetaG._contract_v_face` so ahead compilation and runtime execution
    agree 100% on 2-GEMM vs 3-GEMM selection (zero wasted XLA compiles).
    """
    if float(eff_room_1q) <= 0.0:
        return True
    return 3.5 * float(one_q_m) <= 0.85 * float(eff_room_1q)


def _allow_2gemm_for_branch(
    *,
    Q: int,
    one_q_m: int | float,
    qm_bytes: int | float,
    agreed_room: int | float,
    use_1q_host_v: bool,
    b_is_host_spill: bool,
    consume_fit_factor: bool,
) -> bool:
    """Enforce ``_allow_2gemm_1q_headroom`` across ALL branches (1-q host, Q==1, resident Q>1)."""
    if float(agreed_room) <= 0.0:
        return True
    if use_1q_host_v:
        eff_room = float(agreed_room) + (
            float(qm_bytes) if (not b_is_host_spill and bool(consume_fit_factor)) else 0.0
        )
    elif int(Q) == 1:
        eff_room = float(agreed_room) - (float(one_q_m) if b_is_host_spill else 0.0)
    else:
        eff_room = float(agreed_room) - float(qm_bytes)
    if eff_room <= 0.0:
        return False
    return _allow_2gemm_1q_headroom(one_q_m, eff_room)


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
        self._last_used_2gemm: bool = False

    def _use_2gemm_face(self, *, with_v: bool, need_zt: bool,
                        override: bool | None = None) -> bool:
        """Use exact algebraic 2-GEMM ``V_q = conj(B M B^H)`` when ``write_zeta_file=False`` and FLOP+comm favorable.

        Analytic & empirical crossover: 2-GEMM replaces ``N_G``-width skinny
        ``B^H Z`` + ``W v W^H`` (``4 * mu_pad^2 * N_G``) with ``M = Z v Z^H``
        (``2 * mu_pad^2 * N_G``) plus TWO full ``mu_pad x mu_pad`` 2D SUMMA
        matmuls (``B M`` and ``T B^H``, ``4 * mu_pad^3``) and a ``B^H``
        ``ppermute``.  Live 4xA100 watchdog (Job 63138490) measured that at
        ``N_G / mu_pad = 3.69`` (MoS2 4x4, 30 Ry), 2-GEMM regressed
        ``v_q.1q_gemm`` by +25.5% and spiked HBM by ``+M``; at ``80 Ry 8x8``
        (``N_G / mu_pad = 8.3..12.1``), 2-GEMM wins heavily.  Gate on
        ``N_G > 4.0 * mu_pad`` (plus HBM headroom in ``_contract_v_face``).
        """
        if not with_v or need_zt or self.solver_kind != 'rank_truncate':
            return False
        if int(self.mesh.shape['x']) != int(self.mesh.shape['y']):
            return False
        if override is not None:
            return bool(override)
        mu_pad = int(self.store.mu_pad)
        n_g = int(self.store.g_axis.logical)
        if float(n_g) <= 4.0 * float(mu_pad):
            return False
        if int(self.store.Q) == 1 and mu_pad < 8192 and int(self.store.n_Gt) <= 1:
            return False
        return True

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
                   _force_1q_host_v: bool = False,
                   return_host_spill: bool = False,
                   keep_packed_v: bool = False,
                   _use_2gemm: bool | None = None):
        """Stream every G tile once; return V (Q, μ_pad, μ_pad) at ``P(None,'x','y')`` or a ``QHostSpill``.

        ``v_table`` is ``(Q, ngkmax)`` v(q+G) on the stored sphere.  ``keep``
        ``(Q, n)`` names the sphere slots the head consumers read (slot 0
        first); ζ at them comes back as ``self.shell (Q, μ_pad, n)``.  V and
        the shell are in the canonical (file) centroid order unless
        ``keep_packed_v=True`` (which retains V in ``self.mu_basis`` packed order
        while keeping ``self.shell`` canonical).  With ``zeta_io`` the masked ζ
        tiles are also written to ``zeta_q_G``; ``with_v=False`` (:meth:`write_file`)
        forms and writes ζ only; ``v_table`` is unused and may be ``None``.
        ``consume_fit_factor=True`` transfers ownership of ``self.L_q`` to this
        call and actively frees/deletes the fit factor (device array or
        ``QHostSpill``/``QDiskSpill``) as soon as it is no longer needed across
        all branches (``Q == 1`` 2-GEMM, 3-GEMM / ``Q > 1`` resident, and 1-q
        host streaming).  Pass ``consume_fit_factor=False`` if an external
        caller retains an aliased reference to ``L_q``.  ``return_host_spill=True``
        keeps ``V`` in host RAM as a :class:`QHostSpill` without restoring a
        monolithic ``(Q, μ, μ)`` tensor onto device.
        """
        if self.pending_file is not None and with_v and zeta_io is None:
            return self._contract_v_and_write(
                v_table, keep=keep, print_fn=print_fn,
                consume_fit_factor=consume_fit_factor,
                _force_1q_host_v=_force_1q_host_v,
                return_host_spill=return_host_spill,
                keep_packed_v=keep_packed_v,
                _use_2gemm=_use_2gemm)
        if self.solver_kind in _FACE_KINDS:
            return self._contract_v_face(
                v_table, keep=keep, zeta_io=zeta_io, with_v=with_v,
                consume_fit_factor=consume_fit_factor,
                _force_1q_host_v=_force_1q_host_v,
                return_host_spill=return_host_spill,
                keep_packed_v=keep_packed_v,
                _use_2gemm=_use_2gemm)
        keep = np.asarray(keep, dtype=np.int32)
        if keep.ndim != 2 or keep.shape[0] != self.store.Q:
            raise ValueError(
                f"ZetaG.contract_v: keep must be (Q={self.store.Q}, n) slots; got {keep.shape}.")
        t0 = time.perf_counter()
        if with_v and zeta_io is None:
            V = _contract_v_group_face([self], ((0, 0),), [v_table], keep, t0)[0]
            if return_host_spill:
                from common.collectives import spill_to_q_host
                stats_q6 = np.asarray(
                    jax.device_get(_vq_per_q_gpu_stats_kernel(self.mesh)(V)),
                    dtype=np.float64,
                )
                V = spill_to_q_host(V, delete=True)
                _attach_vq_gpu_stats(V, stats_q6)
                return V
            return V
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
        with st.read_prefetch_session(single_q=False):
            if st.n_Gt > 0:
                st.prefetch_tile(0)
            nxt = st.read_tile(0)
            if st.n_Gt > 1:
                st.prefetch_tile(1)
            for t in range(st.n_Gt):
                Zt = nxt
                t_dev = t0_dev if t == 0 else device_put_process_local_cached(np.int32(t), rep0)
                zt = solve(self.factor, Zt, qngk, t_dev)
                del Zt
                if zeta_io is not None:
                    self._write_tile(zeta_io, zt, t * st.g_tile, program=writer[0])
                    if st.placement == 'disk' and not getattr(st, '_is_rank_local_disk', False):
                        zeta_io.sync_writes()
                del zt
                _zprog.step()
                if t + 1 < st.n_Gt:
                    nxt = st.read_tile(t + 1)
                    if t + 2 < st.n_Gt:
                        st.prefetch_tile(t + 2)
                else:
                    nxt = None
        _zprog.finish()
        if not with_v:
            self.receipt = (f"  μ-batch ζ pass: {st.n_Gt} G tiles, q-local, "
                            f"{time.perf_counter() - t0:.2f}s (store read {st.t_read:.2f}s); zeta file written")
            return None
        V = _contract_v_group_face([self], ((0, 0),), [v_table], keep, t0)[0]
        if return_host_spill:
            from common.collectives import spill_to_q_host
            stats_q6 = np.asarray(
                jax.device_get(_vq_per_q_gpu_stats_kernel(self.mesh)(V)),
                dtype=np.float64,
            )
            V = spill_to_q_host(V, delete=True)
            _attach_vq_gpu_stats(V, stats_q6)
            return V
        return V

    def _contract_v_and_write(self, v_table, *, keep, print_fn=None,
                              consume_fit_factor: bool = False,
                              _force_1q_host_v: bool = False,
                              return_host_spill: bool = False,
                              keep_packed_v: bool = False,
                              _use_2gemm: bool | None = None):
        """Persist the same ζ tiles used in V, then authenticate the closed file.

        The header/dataset already exist with ``zeta_is_done=False``. A failed
        or truncated pass cannot advertise a reusable file. The existing tile
        writer drains before the rank-zero metadata update; no ζ stack is kept.
        """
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
                _force_1q_host_v=_force_1q_host_v,
                return_host_spill=return_host_spill,
                keep_packed_v=keep_packed_v,
                _use_2gemm=_use_2gemm)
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
                                    room_hint: int | None = None,
                                    consume_fit_factor: bool = False,
                                    return_host_spill: bool = False):
        """Overlap face-finalize XLA compiles with ``zeta_fit.mubatch.loop`` GPU work."""
        if self.solver_kind not in _FACE_KINDS:
            return []
        from common.collectives import is_q_spill
        st, mesh, Q = self.store, self.mesh, self.store.Q
        mu = int(st.mu_pad)
        n_keep = int(keep_cols)
        rep = NamedSharding(mesh, P())
        S = jax.ShapeDtypeStruct
        direct_face = getattr(st, '_read_layout', 'q') == 'face'
        need_zt = bool(with_zeta_io)
        use_2gemm = self._use_2gemm_face(with_v=bool(with_v), need_zt=need_zt)
        b_is_host_spill = is_q_spill(self.L_q)
        s_spec = P(None, 'y', None) if use_2gemm else P(None, _XY, None)
        carry = (_shape(mesh, P(None, 'x', 'y'), (Q, mu, mu)) if with_v else None,
                 _shape(mesh, s_spec, (Q, mu, n_keep)))
        s_out_abs = _shape(mesh, P(None, _XY, None), (Q, mu, n_keep))
        if direct_face:
            tile_shape = _shape(mesh, P(None, 'x', 'y'), (Q, mu, int(st.g_tile)))
        else:
            tile_shape = _shape(mesh, P(_XY, None, None), (int(st.Q_pad), mu, int(st.g_tile)))
        from common.gpu_utils import shared_device_room
        raw_room = int(shared_device_room("isdf zeta face apply"))
        if room_hint is not None:
            from runtime.aot_memory import agreed_chunk
            agreed_raw_room = int(agreed_chunk(min(raw_room, int(room_hint))))
        else:
            agreed_raw_room = raw_room
        if agreed_raw_room <= 0:
            return []
        is_accel = any(getattr(d, 'platform', 'cpu') != 'cpu' for d in mesh.local_devices)
        one_q_m = (mu * mu * 16) // _mesh_size(mesh)
        qm_bytes = Q * one_q_m
        tile_bytes = _local_bytes(tile_shape)
        predict_1q_host = _should_use_1q_host_v(
            bool(consume_fit_factor), qm_bytes, one_q_m, tile_bytes, agreed_raw_room,
            Q=Q, b_is_host_spill=b_is_host_spill, with_v=bool(with_v), is_accel=is_accel,
            force_1q_host_v=bool(return_host_spill),
        )
        if (
            use_2gemm
            and not _allow_2gemm_for_branch(
                Q=Q, one_q_m=one_q_m, qm_bytes=qm_bytes,
                agreed_room=agreed_raw_room,
                use_1q_host_v=predict_1q_host,
                b_is_host_spill=b_is_host_spill,
                consume_fit_factor=bool(consume_fit_factor),
            )
        ):
            use_2gemm = False
            s_spec = P(None, _XY, None)
            carry = (_shape(mesh, P(None, 'x', 'y'), (Q, mu, mu)) if with_v else None,
                     _shape(mesh, s_spec, (Q, mu, n_keep)))
        t_abs = S((), jnp.int32, sharding=rep)
        if predict_1q_host:
            room_q_1q = _face_room(
                agreed_raw_room if (b_is_host_spill or not with_v)
                else agreed_raw_room + qm_bytes
            )
            self._precompiled_face_step_1q_room = room_q_1q
            _, _, tile_shape_1q, _ = _read_programs(st, single_q=True)
            step_fn_1q = (
                _face_step_2gemm_kernel(mesh, 1, st.g_tile, direct_face=direct_face)
                if use_2gemm else _face_step_kernel(
                    mesh, 1, st.g_tile, bool(with_v),
                    inverse=(self.solver_kind == 'inverse'),
                    direct_face=direct_face, need_zt=need_zt, room_hint=room_q_1q)
            )
            B_1q_abs = _shape(mesh, P(None, 'x', 'y'), (1, mu, mu))
            v_1q_abs = S((1, int(st.g_axis.carrier)), jnp.complex128, sharding=rep) if with_v else None
            ngk_1q_abs = S((1,), jnp.int32, sharding=rep)
            sl_1q_abs = S((1, n_keep), jnp.int32, sharding=rep)
            carry_1q = (_shape(mesh, P(None, 'x', 'y'), (1, mu, mu)) if with_v else None,
                        _shape(mesh, s_spec, (1, mu, n_keep)))
            futs = [
                _compile_phase(step_fn_1q, B_1q_abs, tile_shape_1q, v_1q_abs, ngk_1q_abs,
                               sl_1q_abs, t_abs, *carry_1q, ahead=True),
                _zero_program(carry_1q, ahead=True),
            ]
            if use_2gemm:
                futs.extend([
                    _compile_phase(_face_2gemm_finish_shell_kernel(mesh), B_1q_abs, carry_1q[1], ahead=True),
                    _compile_phase(_face_2gemm_step1_bm_kernel(mesh), B_1q_abs, carry_1q[0], ahead=True),
                    _compile_phase(_face_2gemm_conj_transpose_kernel(mesh), B_1q_abs, ahead=True),
                    _compile_phase(_face_2gemm_step2_t_bh_conj_kernel(mesh), B_1q_abs, B_1q_abs, ahead=True),
                ])
            if with_v:
                futs.append(_compile_phase(_vq_per_q_gpu_stats_kernel(mesh), carry_1q[0], ahead=True))
                futs.append(_tail_program(self, carry_1q[0], shell=False, q_owned=False, ahead=True))
                futs.append(_tail_program(self, s_out_abs, shell=True, q_owned=False, ahead=True))
            return [f for f in futs if f is not None]
        room_q = _face_room(agreed_raw_room)
        self._precompiled_face_step_room = room_q
        step_fn = (
            _face_step_2gemm_kernel(mesh, Q, st.g_tile, direct_face=direct_face)
            if use_2gemm else _face_step_kernel(
                mesh, Q, st.g_tile, bool(with_v),
                inverse=(self.solver_kind == 'inverse'),
                direct_face=direct_face, need_zt=need_zt, room_hint=room_q)
        )
        v_abs = S((Q, int(st.g_axis.carrier)), jnp.complex128, sharding=rep) if with_v else None
        ngk_abs = S((Q,), jnp.int32, sharding=rep)
        sl_abs = S((Q, n_keep), jnp.int32, sharding=rep)
        factor_abs = _shape(mesh, P(None, 'x', 'y'), (Q, mu, mu)) if b_is_host_spill else self.factor
        futs = [
            _compile_phase(step_fn, factor_abs, tile_shape, v_abs, ngk_abs, sl_abs, t_abs, *carry, ahead=True),
            _zero_program(carry, ahead=True),
        ]
        if use_2gemm:
            futs.append(_compile_phase(_face_2gemm_finish_shell_kernel(mesh), factor_abs, carry[1], ahead=True))
            if Q == 1:
                futs.extend([
                    _compile_phase(_face_2gemm_step1_bm_kernel(mesh), factor_abs, carry[0], ahead=True),
                    _compile_phase(_face_2gemm_conj_transpose_kernel(mesh), factor_abs, ahead=True),
                    _compile_phase(_face_2gemm_step2_t_bh_conj_kernel(mesh), factor_abs, factor_abs, ahead=True),
                ])
            else:
                futs.append(_compile_phase(_face_2gemm_finish_v_multiq_kernel(mesh, Q), factor_abs, carry[0], ahead=True))
        if with_v:
            futs.append(_tail_program(self, carry[0], shell=False, q_owned=False, ahead=True))
            futs.append(_tail_program(self, s_out_abs, shell=True, q_owned=False, ahead=True))
        return [f for f in futs if f is not None]

    def _contract_v_face(self, v_table, *, keep, zeta_io, with_v, print_fn=None,
                         consume_fit_factor: bool = False,
                         _force_1q_host_v: bool = False,
                         return_host_spill: bool = False,
                         keep_packed_v: bool = False,
                         _use_2gemm: bool | None = None):
        """:meth:`contract_v` for the charge channel's face factor (:mod:`isdf.cplus`): each Z
        tile moves to the face, ζ = B(BᴴZ) is formed there (or bypassed via the exact
        2-GEMM algebraic identity ``V_q = conj(B_q M_q B_q^H)`` when ``zeta_io is None``),
        and V and the shell accumulate in their final layouts (V at ``P(None,'x','y')``),
        so no rank holds a whole (μ, μ) tile.

        On accelerators when holding both ``B`` and ``V`` on device would exceed live
        room (``2*QM + F + M > budget``), or whenever ``self.L_q`` is already a host-staged
        :class:`QHostSpill`, automatically runs the 1-q ``QHostSpill`` streaming path so
        device HBM holds only ``1*M`` of ``B_q`` and ``1*M`` of ``V_q`` while host RAM
        stays bounded at ``1*QM`` via progressive ``release_q_slice``.
        """
        from common.collectives import (
            is_q_spill, device_put_process_local, device_put_process_local_cached,
            restore_q_host_spill,
        )
        from common.gpu_utils import shared_device_room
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
        direct_face = getattr(st, '_read_layout', 'q') == 'face'
        need_zt = zeta_io is not None
        use_2gemm = self._use_2gemm_face(with_v=bool(with_v), need_zt=need_zt, override=_use_2gemm)
        self._last_used_2gemm = bool(use_2gemm)
        skip_unpack_v = bool(
            keep_packed_v
            and with_v
            and self.mu_basis is not None
            and not self.mu_basis.is_identity
        )
        s_spec = P(None, 'y', None) if use_2gemm else P(None, _XY, None)
        carry = (_shape(mesh, P(None, 'x', 'y'), (Q, mu, mu)) if with_v else None,
                 _shape(mesh, s_spec, (Q, mu, n_keep)))
        s_out_abs = _shape(mesh, P(None, _XY, None), (Q, mu, n_keep))
        live_room = int(shared_device_room("isdf zeta face apply"))
        _, _, tile_shape, read_peak = _read_programs(st)
        is_accel = any(getattr(d, 'platform', 'cpu') != 'cpu' for d in mesh.local_devices)
        one_q_m = (mu * mu * 16) // _mesh_size(mesh)
        qm_bytes = Q * one_q_m
        agreed_live_room = live_room
        tile_bytes = _local_bytes(tile_shape)
        resident_need = qm_bytes + one_q_m + tile_bytes
        b_is_host_spill = is_q_spill(self.L_q)
        use_1q_host_v = _should_use_1q_host_v(
            bool(consume_fit_factor), qm_bytes, one_q_m, tile_bytes, agreed_live_room,
            Q=Q, b_is_host_spill=b_is_host_spill, with_v=bool(with_v),
            is_accel=is_accel, force_1q_host_v=bool(_force_1q_host_v or return_host_spill),
        )
        # 2-GEMM finalize holds B_q + M_q + T_q + SUMMA panel temps (~3.5*M) on
        # device at once (vs ~2*M + tile for 3-GEMM).  Enforce the headroom gate
        # across ALL branches (1-q host, Q == 1 resident, and Q > 1 resident) so
        # V(q) never spikes HBM past the budget ceiling (matching precompile).
        if (
            use_2gemm
            and _use_2gemm is None
            and not _allow_2gemm_for_branch(
                Q=Q, one_q_m=one_q_m, qm_bytes=qm_bytes,
                agreed_room=agreed_live_room,
                use_1q_host_v=use_1q_host_v,
                b_is_host_spill=b_is_host_spill,
                consume_fit_factor=bool(consume_fit_factor),
            )
        ):
            use_2gemm = False
            self._last_used_2gemm = False
            s_spec = P(None, _XY, None)
            carry = (_shape(mesh, P(None, 'x', 'y'), (Q, mu, mu)) if with_v else None,
                     _shape(mesh, s_spec, (Q, mu, n_keep)))
        if use_1q_host_v:
            return self._contract_v_face_1q_host(
                v_np=v_np, keep=keep, zeta_io=zeta_io, with_v=bool(with_v),
                consume_fit_factor=consume_fit_factor,
                carry=carry, s_out_abs=s_out_abs, direct_face=direct_face,
                need_zt=need_zt, use_2gemm=use_2gemm,
                skip_unpack_v=skip_unpack_v, t0=t0,
                qm_bytes=qm_bytes,
                resident_need=(resident_need if with_v else _local_bytes(tile_shape)),
                agreed_live_room=agreed_live_room,
                return_host_spill=bool(return_host_spill))

        temp_restored_factor = None
        if b_is_host_spill:
            # Q == 1 with host-staged B: restore once and run the resident Q == 1 path.
            factor_op = restore_q_host_spill(self.L_q, consume=bool(consume_fit_factor))
            if consume_fit_factor:
                self.L_q = factor_op
            else:
                temp_restored_factor = factor_op
        else:
            factor_op = self.factor

        T_q = None
        B_h = None
        try:
            v = device_put_process_local(np.ascontiguousarray(v_np), rep) if with_v else None
            ngk = device_put_process_local_cached(np.ascontiguousarray(self.ngk_per_q, dtype=np.int32), rep)
            sl = device_put_process_local_cached(np.ascontiguousarray(keep, dtype=np.int32), rep)
            pre_room = getattr(self, '_precompiled_face_step_room', None)
            step_room = pre_room if (pre_room is not None and live_room >= pre_room) else live_room
            step_fn = (
                _face_step_2gemm_kernel(mesh, Q, st.g_tile, direct_face=direct_face)
                if use_2gemm else _face_step_kernel(
                    mesh, Q, st.g_tile, bool(with_v),
                    inverse=(self.solver_kind == 'inverse'),
                    direct_face=direct_face, need_zt=need_zt, room_hint=step_room)
            )
            # Launch fused step and tail compiles concurrently on helper threads while
            # compiling zeros synchronously on the main thread.
            _compile_phase(step_fn, factor_op, tile_shape, v, ngk, sl, t0_dev, *carry, ahead=True)
            if with_v:
                if not skip_unpack_v:
                    _tail_program(self, carry[0], shell=False, q_owned=False, ahead=True)
                _tail_program(self, s_out_abs, shell=True, q_owned=False, ahead=True)
            zeros = _zero_program(carry)
            e_step, outputs = _compile_phase(step_fn, factor_op, tile_shape, v, ngk, sl, t0_dev, *carry)
            step = _new_bytes(e_step)
            fin_peak = 0
            e_fin_shell = e_bm = e_conj_t = e_t_bh = e_fin_v_multiq = None
            if use_2gemm:
                e_fin_shell, _ = _compile_phase(
                    _face_2gemm_finish_shell_kernel(mesh), factor_op, carry[1])
                fin_peak = max(fin_peak, _new_bytes(e_fin_shell))
                if Q == 1:
                    e_bm, _ = _compile_phase(
                        _face_2gemm_step1_bm_kernel(mesh), factor_op, carry[0])
                    e_conj_t, _ = _compile_phase(
                        _face_2gemm_conj_transpose_kernel(mesh), factor_op)
                    e_t_bh, _ = _compile_phase(
                        _face_2gemm_step2_t_bh_conj_kernel(mesh), factor_op, factor_op)
                    fin_peak = max(fin_peak, _new_bytes(e_bm), _new_bytes(e_conj_t), _new_bytes(e_t_bh))
                else:
                    e_fin_v_multiq, _ = _compile_phase(
                        _face_2gemm_finish_v_multiq_kernel(mesh, Q), factor_op, carry[0])
                    fin_peak = max(fin_peak, _new_bytes(e_fin_v_multiq))
            tail_v_in = [] if (not with_v or skip_unpack_v) else [carry[0]]
            tail_s_in = [s_out_abs] if with_v else []
            tail, tail_peak = _tail_plan([self], tail_v_in, tail_s_in, q_owned=False)
            writer = _write_program(self, outputs[2], q_owned=False) if need_zt else None
            peak = max(
                _single_pass_peak(_local_bytes(tile_shape), read_peak, step, tail_peak, writer, zeta_io),
                fin_peak,
            )
            _admit_finalize(mesh, carry, max(peak, _new_bytes(zeros) - _local_bytes(carry)),
                            f"zeta face finalize G tile {st.g_tile}")
            from common.progress import LoopProgress
            _v_title = ("Coulomb matrix elements <zeta|V_q|zeta>" if with_v else "zeta G-tile write")
            _vprog = LoopProgress(
                st.n_Gt, title=_v_title, item_name="G-tile",
                max_updates=min(st.n_Gt, 10)).start()
            V, S = zeros()
            _pf_ctx = (
                st.read_prefetch_session(single_q=False)
                if hasattr(st, "read_prefetch_session")
                else contextlib.nullcontext()
            )
            _has_pf = hasattr(st, "prefetch_tile")
            with _pf_ctx:
                if _has_pf and st.n_Gt > 0:
                    st.prefetch_tile(0)
                nxt = st.read_tile(0)
                if _has_pf and st.n_Gt > 1:
                    st.prefetch_tile(1)
                for t in range(st.n_Gt):
                    Zt = nxt
                    t_dev = t0_dev if t == 0 else device_put_process_local_cached(np.int32(t), rep)
                    res = e_step(factor_op, Zt, v, ngk, sl, t_dev, V, S)
                    del Zt
                    if need_zt:
                        V, S, zt = res
                        self._write_tile(zeta_io, zt, t * st.g_tile, program=writer[0])
                        if st.placement == 'disk' and not getattr(st, '_is_rank_local_disk', False):
                            zeta_io.sync_writes()
                        del zt
                    else:
                        V, S = res
                    del res
                    _vprog.step()
                    # Dispatch e_step(t) + async write_slab(t) before staging tile t+1
                    # so tile t's D2H/H5Dwrite enters the collective lane ahead of t+1's
                    # H2D transfer and overlaps with host->device staging of tile t+1.
                    if t + 1 < st.n_Gt:
                        nxt = st.read_tile(t + 1)
                        if _has_pf and t + 2 < st.n_Gt:
                            st.prefetch_tile(t + 2)
                    else:
                        nxt = None
            _vprog.finish()
            if use_2gemm:
                W_shell = S
                S = e_fin_shell(factor_op, W_shell)
                _safe_delete_array(W_shell)
                del W_shell
                if Q == 1:
                    M_arr = V
                    T_q = e_bm(factor_op, M_arr)
                    jax.block_until_ready(T_q)
                    _safe_delete_array(M_arr)
                    del M_arr
                    B_h = e_conj_t(factor_op)
                    jax.block_until_ready(B_h)
                    if consume_fit_factor or temp_restored_factor is not None:
                        jax.block_until_ready(S)
                        if consume_fit_factor:
                            self.release_fit_factor(delete=True)
                        if temp_restored_factor is not None:
                            _safe_delete_array(temp_restored_factor)
                            temp_restored_factor = None
                        factor_op = None
                    V = e_t_bh(T_q, B_h)
                    jax.block_until_ready(V)
                    _safe_delete_array(T_q)
                    _safe_delete_array(B_h)
                    T_q = B_h = None
                else:
                    V = e_fin_v_multiq(factor_op, V)
            where = (f"{st.n_Gt} G tiles, on the face"
                     f"{' (2-GEMM)' if use_2gemm else ''}, "
                     f"{time.perf_counter() - t0:.2f}s (store read {st.t_read:.2f}s)")
            if consume_fit_factor or temp_restored_factor is not None:
                # Retire and free B before tail[0](V) unpacks V so B and unpacked V never coexist.
                jax.block_until_ready((V, S) if with_v else S)
                if consume_fit_factor:
                    self.release_fit_factor(delete=True)
                if temp_restored_factor is not None:
                    _safe_delete_array(temp_restored_factor)
                    temp_restored_factor = None
            del factor_op
        except BaseException:
            _safe_delete_array(T_q)
            _safe_delete_array(B_h)
            if temp_restored_factor is not None:
                _safe_delete_array(temp_restored_factor)
            raise
        if not with_v:
            self.receipt = f"  μ-batch ζ pass: {where}; zeta file written"
            return None
        if not skip_unpack_v:
            V = tail[0](V) if tail[0] is not None else V
            tail_s = tail[1]
        else:
            tail_s = tail[0]
        S = tail_s(S) if tail_s is not None else S
        self.shell, self.shell_slots = S, keep
        if return_host_spill:
            from common.collectives import spill_to_q_host
            stats_q6 = np.asarray(
                jax.device_get(_vq_per_q_gpu_stats_kernel(mesh)(V)),
                dtype=np.float64,
            )
            V = spill_to_q_host(V, delete=True)
            _attach_vq_gpu_stats(V, stats_q6)
            if skip_unpack_v:
                V._vq_packed_basis = self.mu_basis
        peak = (jax.local_devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0)
        self.receipt = (f"  μ-batch V_q: {where}; zeta file {'written' if zeta_io is not None else 'not written'}; "
                        f"device peak so far {peak / 1e9:.2f} GB")
        log.debug(self.receipt, extra=record("isdf.mubatch_v", text=self.receipt.strip()))
        return V

    def _contract_v_face_1q_host(
        self, *, v_np, keep, zeta_io, with_v: bool = True,
        consume_fit_factor: bool,
        carry, s_out_abs, direct_face: bool, need_zt: bool,
        use_2gemm: bool, skip_unpack_v: bool, t0: float,
        qm_bytes: int, resident_need: int, agreed_live_room: int,
        return_host_spill: bool = False,
    ):
        """1-q ``QHostSpill`` face finalize: keeps ``B`` and ``V`` from coexisting on GPU."""
        from common.collectives import (
            AsyncQHostWriter,
            PINNED_BURST_FLUSH_BYTES,
            allocate_q_disk_spill,
            allocate_q_host_spill,
            device_put_process_local,
            device_put_process_local_cached,
            is_disk_spill,
            is_q_spill,
            release_host_spill,
            release_q_slice,
            restore_q_host_spill_streaming,
            should_use_disk_q_spill,
            slice_host_spill,
            spill_to_q_host,
        )
        from common.gpu_utils import shared_device_room
        from common.progress import LoopProgress

        st, mesh, Q = self.store, self.mesh, self.store.Q
        mu = int(st.mu_pad)
        n_keep = int(keep.shape[1])
        rep = NamedSharding(mesh, P())
        face_sh = NamedSharding(mesh, P(None, 'x', 'y'))
        t0_dev = device_put_process_local_cached(np.int32(0), rep)
        b_is_host_spill = is_q_spill(self.L_q)
        B_host = None
        V_host = None
        B_q = None
        B_next = None
        T_q = None
        B_h = None
        owns_b_host = False
        if b_is_host_spill:
            B_host = self.L_q
            owns_b_host = bool(consume_fit_factor)
            log.info(
                f"  [ISDF 1-q V_q] reusing pre-staged B_host ({qm_bytes / 1e9:.2f} GB/rank) "
                f"from QHostSpill across Q={Q} 1-q passes (zero re-spill, with_v={bool(with_v)}, "
                f"2gemm={bool(use_2gemm)})"
            )
            if consume_fit_factor:
                # Detach ownership from self.L_q; slots are freed progressively per q below.
                self.L_q = self.lu_piv = None
        else:
            log.info(
                f"  [ISDF 1-q V_q] spilling fit factor ({qm_bytes / 1e9:.2f} GB/rank) to "
                f"QHostSpill for Q={Q} 1-q passes (resident need {resident_need / 1e9:.2f} GB "
                f"> room {agreed_live_room / 1e9:.2f} GB, 2gemm={bool(use_2gemm)})"
            )
            with timing.section("v_q.1q_b_stage"):
                B_host = spill_to_q_host(self.factor, delete=bool(consume_fit_factor))
            owns_b_host = True
            if consume_fit_factor:
                self.release_fit_factor(delete=False)

        S_rows = []
        stats_devs = []
        try:
            # Reuse the caller's already rank-agreed room when B was already on host;
            # re-read only after spilling a device B so freed HBM is visible.
            live_room_1q = (
                int(agreed_live_room) if b_is_host_spill
                else int(shared_device_room("isdf zeta face apply 1q"))
            )
            pre_room_1q = getattr(self, '_precompiled_face_step_1q_room', None)
            step_room_1q = (pre_room_1q if (pre_room_1q is not None and live_room_1q >= pre_room_1q)
                            else live_room_1q)
            step_fn_1q = (
                _face_step_2gemm_kernel(mesh, 1, st.g_tile, direct_face=direct_face)
                if use_2gemm else _face_step_kernel(
                    mesh, 1, st.g_tile, bool(with_v),
                    inverse=(self.solver_kind == 'inverse'),
                    direct_face=direct_face, need_zt=need_zt, room_hint=step_room_1q)
            )
            _, _, tile_shape_1q, read_peak_1q = _read_programs(st, single_q=True)
            S_sds = jax.ShapeDtypeStruct
            B_1q_abs = _shape(mesh, P(None, 'x', 'y'), (1, mu, mu))
            v_1q_abs = S_sds((1, int(st.g_axis.carrier)), jnp.complex128, sharding=rep) if with_v else None
            ngk_1q_abs = S_sds((1,), jnp.int32, sharding=rep)
            sl_1q_abs = S_sds((1, n_keep), jnp.int32, sharding=rep)
            s_spec_1q = P(None, 'y', None) if use_2gemm else P(None, _XY, None)
            carry_1q = (_shape(mesh, P(None, 'x', 'y'), (1, mu, mu)) if with_v else None,
                        _shape(mesh, s_spec_1q, (1, mu, n_keep)))
            zeros_1q = _zero_program(carry_1q)
            e_step_1q, outputs_1q = _compile_phase(
                step_fn_1q, B_1q_abs, tile_shape_1q, v_1q_abs, ngk_1q_abs, sl_1q_abs,
                t0_dev, *carry_1q)
            fin_1q_peak = 0
            e_fin_shell_1q = e_bm_1q = e_conj_t_1q = e_t_bh_1q = None
            if use_2gemm:
                e_fin_shell_1q, _ = _compile_phase(
                    _face_2gemm_finish_shell_kernel(mesh), B_1q_abs, carry_1q[1])
                e_bm_1q, _ = _compile_phase(
                    _face_2gemm_step1_bm_kernel(mesh), B_1q_abs, carry_1q[0])
                e_conj_t_1q, _ = _compile_phase(
                    _face_2gemm_conj_transpose_kernel(mesh), B_1q_abs)
                e_t_bh_1q, _ = _compile_phase(
                    _face_2gemm_step2_t_bh_conj_kernel(mesh), B_1q_abs, B_1q_abs)
                fin_1q_peak = max(
                    _new_bytes(e_fin_shell_1q),
                    _new_bytes(e_bm_1q),
                    _new_bytes(e_conj_t_1q),
                    _new_bytes(e_t_bh_1q),
                )
            # Unpack non-identity PackedCentroidBasis per-q inside the loop (1*M temp)
            # unless keep_packed_v=True keeps V directly in packed order (0 unpack + 0 wedge repack).
            e_vq_stats = None
            if with_v:
                if skip_unpack_v:
                    tail_1q_v = None
                    v_1q_out = carry_1q[0]
                    tail_1q_peak = 0
                else:
                    tail_1q_v, v_1q_out = _tail_program(self, carry_1q[0], shell=False, q_owned=False)
                    tail_1q_peak = _new_bytes(tail_1q_v) if tail_1q_v is not None else 0
                v_canon_shape = (Q, int(v_1q_out.shape[1]), int(v_1q_out.shape[2]))
                _b_is_disk_local = is_disk_spill(B_host)
                _use_disk_v = _b_is_disk_local
                if not _use_disk_v:
                    _v_is_cpu = all(
                        getattr(d, "platform", "cpu") == "cpu" for d in mesh.local_devices
                    )
                    if not _v_is_cpu:
                        from common.gpu_utils import host_bytes_per_process
                        _v_qm = (
                            float(Q)
                            * float(int(v_1q_out.shape[1]) * int(v_1q_out.shape[2]) * 16)
                            / float(max(1, int(mesh.size)))
                        )
                        _v_n_loc = max(1, len(mesh.local_devices))
                        _v_hcap = float(host_bytes_per_process(0.75)) / float(_v_n_loc)
                        _v_live = float(qm_bytes) if (not owns_b_host) else 0.0
                        _use_disk_v = should_use_disk_q_spill(
                            qm_bytes=_v_qm,
                            host_budget_bytes=_v_hcap,
                            live_host_bytes=_v_live,
                            is_cpu=_v_is_cpu,
                        )
                if _use_disk_v:
                    _v_sdir = (
                        getattr(B_host, "_scratch_dir", None)
                        or (os.path.dirname(os.path.abspath(st.path))
                            if getattr(st, "path", None) else None)
                        or (os.path.dirname(os.path.abspath(self.path))
                            if self.path and self.path != "unused" else None)
                    )
                    V_host = allocate_q_disk_spill(
                        v_canon_shape, jnp.complex128, face_sh,
                        scratch_dir=_v_sdir, tag="vq",
                    )
                else:
                    V_host = allocate_q_host_spill(v_canon_shape, jnp.complex128, face_sh)
                if return_host_spill:
                    e_vq_stats, _ = _compile_phase(_vq_per_q_gpu_stats_kernel(mesh), v_1q_out)
            else:
                tail_1q_v = None
                tail_1q_peak = 0
                V_host = None
            writer_1q = _write_program(self, outputs_1q[2], q_owned=False) if need_zt else None
            peak_1q = max(
                _single_pass_peak(
                    _local_bytes(tile_shape_1q), read_peak_1q, _new_bytes(e_step_1q),
                    tail_1q_peak, writer_1q, zeta_io),
                fin_1q_peak,
            )
            admitted_peak_1q = _admit_finalize(
                mesh, (B_1q_abs, *carry_1q),
                max(peak_1q, _new_bytes(zeros_1q) - _local_bytes(carry_1q)),
                f"zeta face 1-q host finalize G tile {st.g_tile}")
            if admitted_peak_1q is None:
                admitted_peak_1q = int(_local_bytes((B_1q_abs, *carry_1q)) + peak_1q)
            slice_bytes_1q = (
                max(int(_local_bytes(B_1q_abs)), int(_local_bytes(v_1q_out)))
                if with_v else int(_local_bytes(B_1q_abs))
            )
            overlap = bool(with_v and (live_room_1q >= int(admitted_peak_1q)))
            # Drain q async D2H before q+1 H2D when 1*M >= 512 MiB so multi-GB
            # D2H and H2D bursts never overlap in PJRT's pinned host BFC pool.
            flush_before_h2d = bool(
                with_v and (slice_bytes_1q >= int(PINNED_BURST_FLUSH_BYTES))
            )

            _v_title = (
                f"Coulomb <zeta|V_q|zeta> (1-q host-staged{', 2-GEMM' if use_2gemm else ''})"
                if with_v else "zeta G-tile write (1-q host-staged)"
            )
            _vprog = LoopProgress(
                Q * st.n_Gt, title=_v_title,
                item_name="q-G-tile", max_updates=min(Q * st.n_Gt, 10)).start()
            b_is_disk = is_disk_spill(B_host)
            with st.read_prefetch_session(single_q=True) as _posix_pf_active:
                if Q > 0 and st.n_Gt > 0:
                    st.prefetch_tile(0, q_idx=0)
                if b_is_disk and Q > 0:
                    B_host.prefetch(0)
                with AsyncQHostWriter() as v_writer:
                    for q in range(Q):
                        if B_next is not None:
                            B_q = B_next
                            B_next = None
                        else:
                            with timing.section("v_q.1q_b_stage"):
                                B_q = slice_host_spill(B_host, q, q + 1)
                        if b_is_disk and q + 1 < Q:
                            B_host.prefetch(q + 1)
                        v_q = (device_put_process_local(np.ascontiguousarray(v_np[q:q + 1]), rep)
                               if with_v else None)
                        ngk_q = device_put_process_local_cached(
                            np.ascontiguousarray(self.ngk_per_q[q:q + 1], dtype=np.int32), rep)
                        sl_q = device_put_process_local_cached(
                            np.ascontiguousarray(keep[q:q + 1], dtype=np.int32), rep)
                        with timing.section("v_q.1q_zstore_read"):
                            nxt = st.read_tile(0, q_idx=q)
                        if st.n_Gt > 1:
                            st.prefetch_tile(1, q_idx=q)
                        elif q + 1 < Q:
                            st.prefetch_tile(0, q_idx=q + 1)
                        # Flush previous q's async D2H after B_q and tile-0 H2D overlap,
                        # before q's compute allocates carry/peak HBM (<= 0 B net peak rise).
                        if with_v and q > 0 and not flush_before_h2d:
                            with timing.section("v_q.1q_v_d2h"):
                                v_writer.flush()
                        elif not flush_before_h2d:
                            v_writer.flush()
                        V_q, S_q = zeros_1q()
                        for t in range(st.n_Gt):
                            Zt_q = nxt
                            t_dev = t0_dev if t == 0 else device_put_process_local_cached(np.int32(t), rep)
                            with timing.section("v_q.1q_gemm") as _sec_gemm:
                                res = e_step_1q(B_q, Zt_q, v_q, ngk_q, sl_q, t_dev, V_q, S_q)
                                _sec_gemm.watch(res)
                            del Zt_q
                            if need_zt:
                                V_q, S_q, zt_q = res
                                with timing.section("v_q.1q_zeta_write"):
                                    self._write_tile(
                                        zeta_io, zt_q, t * st.g_tile,
                                        program=writer_1q[0], q_offset=q)
                                    if st.placement == 'disk' and not getattr(st, '_is_rank_local_disk', False):
                                        zeta_io.sync_writes()
                                del zt_q
                            else:
                                V_q, S_q = res
                            del res
                            _vprog.step(note=f"q {q + 1}/{Q}, G-tile {t + 1}/{st.n_Gt}")
                            if t + 1 < st.n_Gt:
                                with timing.section("v_q.1q_zstore_read"):
                                    nxt = st.read_tile(t + 1, q_idx=q)
                                if t + 2 < st.n_Gt:
                                    st.prefetch_tile(t + 2, q_idx=q)
                                elif q + 1 < Q:
                                    st.prefetch_tile(0, q_idx=q + 1)
                            else:
                                nxt = None
                        if use_2gemm:
                            with timing.section("v_q.1q_gemm"):
                                W_shell_q = S_q
                                S_q = e_fin_shell_1q(B_q, W_shell_q)
                                jax.block_until_ready(S_q)
                                _safe_delete_array(W_shell_q)
                                del W_shell_q
                                M_q = V_q
                                T_q = e_bm_1q(B_q, M_q)
                                jax.block_until_ready(T_q)
                                _safe_delete_array(M_q)
                                del M_q
                                B_h = e_conj_t_1q(B_q)
                                jax.block_until_ready(B_h)
                                B_q.delete()
                                B_q = None
                                if owns_b_host:
                                    release_q_slice(B_host, q, q + 1)
                                V_q = e_t_bh_1q(T_q, B_h)
                                jax.block_until_ready(V_q)
                                _safe_delete_array(T_q)
                                _safe_delete_array(B_h)
                                T_q = B_h = None
                            del v_q
                        else:
                            with timing.section("v_q.1q_gemm"):
                                jax.block_until_ready((V_q, S_q) if with_v else S_q)
                            B_q.delete()
                            B_q = None
                            del v_q
                            if owns_b_host:
                                release_q_slice(B_host, q, q + 1)
                        if with_v:
                            if tail_1q_v is not None:
                                with timing.section("v_q.1q_gemm"):
                                    V_q = tail_1q_v(V_q)
                                    if not overlap:
                                        jax.block_until_ready(V_q)
                            if e_vq_stats is not None:
                                st_q = e_vq_stats(V_q)
                                if not overlap:
                                    jax.block_until_ready(st_q)
                                stats_devs.append(st_q)
                            with timing.section("v_q.1q_v_d2h"):
                                v_writer.submit(V_host, q, V_q, delete=True, overlap=overlap)
                            del V_q
                        if q + 1 < Q:
                            if flush_before_h2d:
                                with timing.section("v_q.1q_v_d2h"):
                                    v_writer.flush()
                            with timing.section("v_q.1q_b_stage"):
                                B_next = slice_host_spill(B_host, q + 1, q + 2)
                        S_rows.append(S_q)
                    if with_v:
                        with timing.section("v_q.1q_v_d2h"):
                            v_writer.flush()
                    else:
                        v_writer.flush()
            _vprog.finish(details=((
                "route",
                f"1-q {'QDiskSpill' if b_is_disk else 'QHostSpill'} (B {'reused' if b_is_host_spill else 'spilled'}, "
                f"2gemm={use_2gemm}, posix_prefetch={_posix_pf_active}, "
                f"async_d2h={overlap}, kept_on_host={bool(return_host_spill)}, "
                f"packed_v={skip_unpack_v})",
            ),))
            if owns_b_host and b_is_disk and B_host is not None:
                release_host_spill(B_host)
            if not with_v:
                del S_rows
                where = (f"{st.n_Gt} G tiles x {Q} 1-q host-staged passes, on the face, "
                         f"{time.perf_counter() - t0:.2f}s (store read {st.t_read:.2f}s)")
                self.receipt = f"  μ-batch ζ pass: {where}; zeta file written"
                return None
            S = _concat_q_mush(mesh, Q)(tuple(S_rows))
            del S_rows
            tail_s, _ = _tail_program(self, s_out_abs, shell=True, q_owned=False)
            S = tail_s(S) if tail_s is not None else S
            self.shell, self.shell_slots = S, keep
            if return_host_spill:
                if stats_devs:
                    stats_q6 = np.concatenate(
                        [np.asarray(x, dtype=np.float64) for x in jax.device_get(stats_devs)],
                        axis=0,
                    )
                    _attach_vq_gpu_stats(V_host, stats_q6)
                if skip_unpack_v:
                    V_host._vq_packed_basis = self.mu_basis
                log.info(
                    f"  [ISDF 1-q V_q] keeping V_q in "
                    f"{'QDiskSpill' if is_disk_spill(V_host) else 'QHostSpill'} "
                    f"({qm_bytes / 1e9:.2f} GB/rank, "
                    f"0 B full-V_q GPU restore, packed={skip_unpack_v})"
                )
                V = V_host
            else:
                with timing.section("v_q.1q_v_restore"):
                    V = restore_q_host_spill_streaming(V_host, consume=True)
        except BaseException:
            for _arr in (B_q, B_next, T_q, B_h):
                _safe_delete_array(_arr)
            if owns_b_host and B_host is not None:
                release_host_spill(B_host)
            if V_host is not None:
                release_host_spill(V_host)
            raise

        where = (f"{st.n_Gt} G tiles x {Q} 1-q host-staged passes, on the face"
                 f"{' (2-GEMM)' if use_2gemm else ''}, "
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

    def release_fit_factor(self, *, delete: bool = False):
        """Retire this owner's factor after its last contraction, retaining head columns.

        The consuming driver calls this only after all G tiles and requested
        writes have completed.  With default ``delete=False``, device arrays
        are NOT deleted so other owners' external references remain valid;
        pass ``delete=True`` only when ownership was explicitly transferred
        (e.g. ``contract_v(..., consume_fit_factor=True)``).  ``QHostSpill`` /
        ``QDiskSpill`` handles owned by ``ZetaG`` are always released.
        """
        from common.collectives import is_q_spill, release_host_spill
        lq, piv = self.L_q, self.lu_piv
        self.L_q = self.lu_piv = None
        if is_q_spill(lq):
            release_host_spill(lq)
        elif delete:
            _safe_delete_array(lq)
        if delete and piv is not None:
            _safe_delete_array(piv)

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
    key = ('b_bh_jit', _mesh_id(mesh))
    fn = _kernel_cache.get(key)
    if fn is None:
        from jax import shard_map

        def local(b, z):
            zx = jax.lax.all_gather(z, 'y', axis=2, tiled=True)                 # (Q, mu/p, g)
            y = jnp.einsum('qkg,qkn->qgn', jnp.conj(zx), b)                      # (Q, g, mu/p)
            y = ordered_psum(y, 'x')
            out = jnp.einsum('qmn,qgn->qmg', b, jnp.conj(y))                     # (Q, mu/p, g)
            return ordered_psum_scatter(out, 'y', scatter_dimension=2, tiled=True)

        face = P(None, 'x', 'y')
        sm = shard_map(local, mesh=mesh, in_specs=(face, face), out_specs=face,
                       check_vma=False)
        fn = jax.jit(sm, out_shardings=NamedSharding(mesh, face))
        _kernel_cache[key] = fn
    return fn(B, Z)


def _f_apply(mesh, F, Z):
    """``F Z`` on the face with ``F`` stationary: only the thin (mu, g) operand moves."""
    from jax import shard_map
    from common.collectives import to_transpose_partner
    p = int(mesh.shape['x'])

    def local(f, z):
        zx = jax.lax.all_gather(z, 'y', axis=2, tiled=True)                 # (Q, mu/p, g)
        zy = to_transpose_partner(zx, p)                                    # (Q, mu/p, g), k in y
        out = jnp.einsum('qmk,qkg->qmg', f, zy)                             # (Q, mu/p, g)
        return ordered_psum_scatter(out, 'y', scatter_dimension=2, tiled=True)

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


def _face_step_2gemm_kernel(mesh, Q, g_tile, *, direct_face=False):
    """Exact algebraic 2-GEMM face step for ``write_zeta_file=False`` (square mesh).

    For ``ζ = B (B^H Z)`` with ``Y = Z^H B`` (so ``W = B^H Z = conj(Y)^T``):

    1. ``y = ordered_psum(conj(all_gather(z, 'y'))^T @ b, 'x')`` (GEMM 1, local)
    2. Mask ``y`` to ``g < ngk``, accumulate shell columns ``W_shell += conj(y) @ hit``
    3. ``y_x = to_transpose_partner(y, p)`` (thin ``ppermute``)
    4. ``M += conj(y_x * v_t) @ y`` (GEMM 2, 100% local, zero collectives!)

    After all tiles finish, ONE final ``V = conj(B @ M @ B^H)`` and
    ``S = B @ W_shell`` recovers ``V = Σ_G conj(ζ) v_G ζ^T`` and ``S`` to
    machine precision (< 1e-13) for arbitrary complex non-Hermitian ``B``, ``Z``, ``v``.
    """
    from common.collectives import to_transpose_partner
    from distrib_la import cuda_lhs_jit

    key = ('face_step_2gemm', _mesh_id(mesh), int(Q), int(g_tile), bool(direct_face))
    hit = _kernel_cache.get(key)
    if hit is not None:
        return hit
    p = int(mesh.shape['x'])
    if p != int(mesh.shape['y']):
        raise ValueError("_face_step_2gemm_kernel requires a square mesh")
    face = NamedSharding(mesh, P(None, 'x', 'y'))
    ws_sh = NamedSharding(mesh, P(None, 'y', None))
    to_face = None if direct_face else _to_mu_owner(mesh, Q, 'xy')
    n_q = int(Q)
    g_t = int(g_tile)

    def _one_q_local(b, z, v_q, ngk_q, sl_q, t, m_acc, ws_acc):
        zx = jax.lax.all_gather(z, 'y', axis=2, tiled=True)                 # (1, mu/p, g_t)
        y = jnp.einsum('qkg,qkn->qgn', jnp.conj(zx), b)                     # (1, g_t, mu/p)
        y = ordered_psum(y, 'x')                                            # (1, g_t, mu/p), n in 'y'
        g_idx = t * g_t + jnp.arange(g_t, dtype=jnp.int32)                  # (g_t,)
        mask = g_idx[None, :] < ngk_q[:, None]                              # (1, g_t)
        y = jnp.where(mask[:, :, None], y, jnp.zeros((), y.dtype))
        vt = jnp.where(
            mask,
            jnp.take(v_q, jnp.clip(g_idx, 0, v_q.shape[-1] - 1), axis=1),
            jnp.zeros((), v_q.dtype),
        )                                                                   # (1, g_t)
        hit_m = (sl_q[:, None, :] == g_idx[None, :, None]).astype(y.dtype)  # (1, g_t, n_keep)
        ws_new = ws_acc + jnp.einsum('qgn,qgs->qns', jnp.conj(y), hit_m)    # (1, mu/p, n_keep)
        y_x = to_transpose_partner(y, p)                                    # (1, g_t, mu/p), n in 'x'
        lhs = jnp.conj(y_x * vt[:, :, None])                                # (1, g_t, mu/p)
        m_new = m_acc + jnp.einsum('qgn,qgm->qnm', lhs, y)                  # (1, mu/p, mu/p)
        return m_new, ws_new

    _one_q_sm = shard_map(
        _one_q_local,
        mesh=mesh,
        in_specs=(P(None, 'x', 'y'), P(None, 'x', 'y'), P(), P(), P(), P(),
                  P(None, 'x', 'y'), P(None, 'y', None)),
        out_specs=(P(None, 'x', 'y'), P(None, 'y', None)),
        check_vma=False,
    )

    def step(B, Z_in, v, ngk, sl, t, M, W_shell):
        Z_face = Z_in if to_face is None else to_face(Z_in)
        if n_q <= 1:
            return _one_q_sm(B, Z_face, v, ngk, sl, t, M, W_shell)

        def scan_body(carry, q):
            M_c, W_c = carry
            B_q = jax.lax.dynamic_slice_in_dim(B, q, 1, axis=0)
            Z_q = jax.lax.dynamic_slice_in_dim(Z_face, q, 1, axis=0)
            v_q = jax.lax.dynamic_slice_in_dim(v, q, 1, axis=0)
            ngk_q = jax.lax.dynamic_slice_in_dim(ngk, q, 1, axis=0)
            sl_q = jax.lax.dynamic_slice_in_dim(sl, q, 1, axis=0)
            M_q = jax.lax.dynamic_slice_in_dim(M_c, q, 1, axis=0)
            W_q = jax.lax.dynamic_slice_in_dim(W_c, q, 1, axis=0)
            M_q_new, W_q_new = _one_q_sm(B_q, Z_q, v_q, ngk_q, sl_q, t, M_q, W_q)
            M_c = jax.lax.with_sharding_constraint(
                jax.lax.dynamic_update_slice_in_dim(M_c, M_q_new, q, axis=0), face)
            W_c = jax.lax.with_sharding_constraint(
                jax.lax.dynamic_update_slice_in_dim(W_c, W_q_new, q, axis=0), ws_sh)
            return (M_c, W_c), None

        (M_out, W_out), _ = jax.lax.scan(
            scan_body, (M, W_shell), jnp.arange(n_q, dtype=jnp.int32), unroll=1)
        return M_out, W_out

    fn = cuda_lhs_jit(mesh, step, donate_argnums=(6, 7))
    _kernel_cache[key] = fn
    return fn


def _face_2gemm_finish_shell_kernel(mesh):
    """Form ``S = B @ W_shell`` at ``P(None, ('x', 'y'), None)`` from ``W_shell`` at ``P(None, 'y', None)``."""
    key = ('face_2gemm_finish_shell', _mesh_id(mesh))
    hit = _kernel_cache.get(key)
    if hit is not None:
        return hit
    py = int(mesh.shape['y'])

    def _local(b, ws):
        s_loc = jnp.einsum('qmn,qns->qms', b, ws)                           # (Q, mu/px, n_keep)
        if py == 1:
            return s_loc
        return ordered_psum_scatter(s_loc, 'y', scatter_dimension=1, tiled=True)

    sm = shard_map(
        _local,
        mesh=mesh,
        in_specs=(P(None, 'x', 'y'), P(None, 'y', None)),
        out_specs=P(None, _XY, None),
        check_vma=False,
    )
    fn = jax.jit(sm, out_shardings=NamedSharding(mesh, P(None, _XY, None)))
    _kernel_cache[key] = fn
    return fn


def _face_2gemm_conj_transpose_kernel(mesh):
    """Exact square-mesh ``B^H`` on ``P(None, 'x', 'y')`` via diagonal ``to_transpose_partner``."""
    from common.collectives import to_transpose_partner

    key = ('face_2gemm_conj_transpose', _mesh_id(mesh))
    hit = _kernel_cache.get(key)
    if hit is not None:
        return hit
    px = int(mesh.shape['x'])

    def _local(b):
        return to_transpose_partner(jnp.conj(jnp.swapaxes(b, 1, 2)), px)

    sm = shard_map(
        _local,
        mesh=mesh,
        in_specs=(P(None, 'x', 'y'),),
        out_specs=P(None, 'x', 'y'),
        check_vma=False,
    )
    fn = jax.jit(sm, out_shardings=NamedSharding(mesh, P(None, 'x', 'y')))
    _kernel_cache[key] = fn
    return fn


def _face_2gemm_step1_bm_kernel(mesh):
    """Step 1 of 2-GEMM finalize: ``T = B @ M`` at ``P(None, 'x', 'y')`` (strictly ``<= 3*M + panels``)."""
    from distrib_la import cuda_lhs_jit, matmul

    key = ('face_2gemm_step1_bm', _mesh_id(mesh))
    hit = _kernel_cache.get(key)
    if hit is not None:
        return hit
    face = NamedSharding(mesh, P(None, 'x', 'y'))

    def _fn(B, M):
        return matmul(B, M, mesh=mesh, transa='N', transb='N',
                      batched_route='auto', budget_bytes=None)

    fn = cuda_lhs_jit(mesh, _fn, out_shardings=face)
    _kernel_cache[key] = fn
    return fn


def _face_2gemm_step2_t_bh_conj_kernel(mesh):
    """Step 2 of 2-GEMM finalize: ``V = conj(T @ B_h)`` at ``P(None, 'x', 'y')`` (strictly ``<= 3*M + panels``)."""
    from distrib_la import cuda_lhs_jit, matmul

    key = ('face_2gemm_step2_t_bh_conj', _mesh_id(mesh))
    hit = _kernel_cache.get(key)
    if hit is not None:
        return hit
    face = NamedSharding(mesh, P(None, 'x', 'y'))

    def _fn(T, B_h):
        return jnp.conj(matmul(T, B_h, mesh=mesh, transa='N', transb='N',
                               batched_route='auto', budget_bytes=None))

    fn = cuda_lhs_jit(mesh, _fn, out_shardings=face)
    _kernel_cache[key] = fn
    return fn


def _face_2gemm_finish_v_multiq_kernel(mesh, Q):
    """In-place per-q ``lax.scan`` finalizing ``V[q] = conj(B[q] @ M[q] @ B[q]^H)`` (O(1*M) temp)."""
    from common.collectives import to_transpose_partner
    from distrib_la import cuda_lhs_jit, matmul

    key = ('face_2gemm_finish_v_multiq', _mesh_id(mesh), int(Q))
    hit = _kernel_cache.get(key)
    if hit is not None:
        return hit
    px = int(mesh.shape['x'])
    face = NamedSharding(mesh, P(None, 'x', 'y'))
    n_q = int(Q)
    conj_t_sm = shard_map(
        lambda b: to_transpose_partner(jnp.conj(jnp.swapaxes(b, 1, 2)), px),
        mesh=mesh,
        in_specs=(P(None, 'x', 'y'),),
        out_specs=P(None, 'x', 'y'),
        check_vma=False,
    )

    def _finish(B, M):
        def scan_body(M_carry, q):
            B_q = jax.lax.dynamic_slice_in_dim(B, q, 1, axis=0)
            M_q = jax.lax.dynamic_slice_in_dim(M_carry, q, 1, axis=0)
            T_q = matmul(B_q, M_q, mesh=mesh, transa='N', transb='N',
                         batched_route='auto', budget_bytes=None)
            B_h = conj_t_sm(B_q)
            V_q = jnp.conj(matmul(T_q, B_h, mesh=mesh, transa='N', transb='N',
                                  batched_route='auto', budget_bytes=None))
            M_carry = jax.lax.with_sharding_constraint(
                jax.lax.dynamic_update_slice_in_dim(M_carry, V_q, q, axis=0), face)
            return M_carry, None

        V_out, _ = jax.lax.scan(
            scan_body, M, jnp.arange(n_q, dtype=jnp.int32), unroll=1)
        return V_out

    fn = cuda_lhs_jit(mesh, _finish, donate_argnums=(1,), out_shardings=face)
    _kernel_cache[key] = fn
    return fn


def _vq_per_q_gpu_stats_kernel(mesh):
    """Exact per-q ``(Q, 6)`` = ``[n_bad, n_nan, max_abs_fin, max_abs_raw, max_2abs_imag, max_abs_real_fin]``."""
    key = ('vq_per_q_gpu_stats', _mesh_id(mesh))
    hit = _kernel_cache.get(key)
    if hit is not None:
        return hit

    def _local(v):
        if jnp.iscomplexobj(v):
            re, im = jnp.real(v), jnp.imag(v)
            fin = jnp.isfinite(re) & jnp.isfinite(im)
            nan = jnp.isnan(re) | jnp.isnan(im)
            fin_re = jnp.isfinite(re)
            abs_v = jnp.abs(v)
            mag_fin = jnp.where(fin, abs_v, 0.0)
            mag_re_fin = jnp.where(fin_re, jnp.abs(re), 0.0)
            anti = jnp.max(2.0 * jnp.abs(im), axis=(1, 2)).astype(jnp.float64)
        else:
            fin = jnp.isfinite(v)
            nan = jnp.isnan(v)
            abs_v = jnp.abs(v)
            mag_fin = jnp.where(fin, abs_v, 0.0)
            mag_re_fin = mag_fin
            anti = jnp.zeros((v.shape[0],), dtype=jnp.float64)
        counts = jax.lax.psum(  # exact-reduce: exact integer finite/NaN counts per q
            jnp.stack((
                jnp.sum(~fin, axis=(1, 2)).astype(jnp.int64),
                jnp.sum(nan, axis=(1, 2)).astype(jnp.int64),
            ), axis=1),
            _XY,
        ).astype(jnp.float64)
        maxima = jax.lax.pmax(
            jnp.stack((
                jnp.max(mag_fin, axis=(1, 2)).astype(jnp.float64),
                jnp.max(abs_v, axis=(1, 2)).astype(jnp.float64),
                anti,
                jnp.max(mag_re_fin, axis=(1, 2)).astype(jnp.float64),
            ), axis=1),
            _XY,
        )
        return jnp.concatenate((counts, maxima), axis=1)

    fn = jax.jit(shard_map(
        _local,
        mesh=mesh,
        in_specs=P(None, 'x', 'y'),
        out_specs=P(),
        check_vma=False,
    ))
    _kernel_cache[key] = fn
    return fn


def _attach_vq_gpu_stats(v_host, stats_q6: np.ndarray) -> None:
    """Attach precomputed per-q GPU norm/finite/imag stats onto a ``QHostSpill``."""
    arr = np.asarray(stats_q6, dtype=np.float64)
    if arr.ndim != 2 or arr.shape != (int(v_host.shape[0]), 6):
        return
    v_host._vq_gpu_stats = {
        "shape": tuple(int(s) for s in v_host.shape),
        "n_bad": np.ascontiguousarray(arr[:, 0], dtype=np.float64),
        "n_nan": np.ascontiguousarray(arr[:, 1], dtype=np.float64),
        "max_abs_fin": np.ascontiguousarray(arr[:, 2], dtype=np.float64),
        "max_abs_raw": np.ascontiguousarray(arr[:, 3], dtype=np.float64),
        "max_2abs_imag": np.ascontiguousarray(arr[:, 4], dtype=np.float64),
        "max_abs_real_fin": np.ascontiguousarray(arr[:, 5], dtype=np.float64),
    }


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
    _pf_avail = None
    if len(zetas) > 1 and any(z.store.placement == 'disk' for z in zetas):
        from common.gpu_utils import host_bytes_per_process
        _pf_avail = float(host_bytes_per_process(0.9)) / float(len(zetas))
    with contextlib.ExitStack() as _pf_stack:
        for z in zetas:
            _pf_stack.enter_context(
                z.store.read_prefetch_session(single_q=False, host_avail_bytes=_pf_avail)
            )
        if st0.n_Gt > 0:
            for z in zetas:
                z.store.prefetch_tile(0)
        for t in range(st0.n_Gt):
            t_dev = t0_dev if t == 0 else device_put_process_local_cached(np.int32(t), rep)
            zt = []
            for z, (move, solve) in zip(zetas, programs):
                Z = z.store.read_tile(t)
                if t + 1 < st0.n_Gt:
                    z.store.prefetch_tile(t + 1)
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
