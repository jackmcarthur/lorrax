"""Density-weighted k-means with PBC for ISDF sampling-point selection.

Distances use the metric tensor ``G = avec @ avec.T`` (rows-of-avec are
lattice vectors) and the min image of ``df + n`` over a precomputed
integer-offset table. Its bounds are derived from the metric, so a skew
or unreduced cell can require offsets beyond the adjacent images.

Public surface:

* ``weighted_kmeans_jax`` — driver. The entire Lloyd loop runs to
  convergence on device, with the real-space grid distributed.
* ``kmeans_pp_init`` — k-means++ seed via Gumbel-max on log-weights.
* ``build_min_image_offsets`` — startup-time table of relevant images.
* ``snap_centroids_to_grid``, ``ensure_unique_centroids`` — host-side
  helpers used by the CLI.

Device placement, mesh construction and the one collective this
algorithm needs live in :mod:`centroid.distribution`, not here.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax

from common import timing
from common.log import get_logger, message
from . import distribution as dist
from ffi import _services as _lx_services        # noqa: F401
_lx_services.ensure_on_path()
import symmetry_maps as _sym                     # noqa: E402

log = get_logger(__name__)

BOHR_TO_ANG = 0.529177210544

#: Version of the k-means point selection (this module's seeding, Lloyd loop
#: and grid snap, and ``kmeans_cli.select_points``' over-sampling and prune).
#: Bump it with any change that moves the selected points for fixed inputs:
#: caches keyed on it (the htransform node cache,
#: ``bandstructure.fh_interp.htransform_nodes``) are then recomputed.
KMEANS_VERSION = "kmeans-isdf-v4"   # v4: orbit Lloyd sums over grid orbits


# ─────────────────────────────────────────────────────────────────────────
# PBC distance: lattice-aware min-image offset table
# ─────────────────────────────────────────────────────────────────────────

_MIN_IMAGE_OFFSETS_CACHE: dict[tuple[bytes, int], np.ndarray] = {}
_MIN_IMAGE_OFFSETS_CACHE_MAX = 64


def build_min_image_offsets(metric_tensor, search_radius: int = 1) -> np.ndarray:
    """Complete offset table for the closest image of a centred displacement.

    Returns ``(M, 3)`` int32 with identity at ``[0]``. Typical M: 1 for
    cubic / orthorhombic, 5 for 2D-hex-with-orthogonal-c, 7 for primitive
    FCC. ``search_radius`` is a lower bound on the enumerated range, never
    a cap that can silently omit a winning image.

    A winner ``x = df+n`` has ``x.T@G@x <= df.T@G@df <= D``, where ``D`` is
    the largest value at the eight vertices of the centred unit cube.
    Cauchy--Schwarz gives ``|x_i| <= sqrt(D * (G^-1)[i,i])``. Hence every
    possible winner lies in a finite integer box. Within that box, discard
    an offset ``n`` only if another ``m`` is no farther *everywhere* in the
    cube: ``n.T@G@n - m.T@G@m >= ||G@(n-m)||_1``. This is an exact linear
    inequality over the cube, unlike sampling displacements on a mesh.
    """
    import itertools as _it
    G = np.ascontiguousarray(metric_tensor, dtype=np.float64)
    R = int(search_radius)
    cache_key = None
    if G.shape == (3, 3) and R >= 0:
        cache_key = (G.tobytes(), R)
        hit = _MIN_IMAGE_OFFSETS_CACHE.get(cache_key)
        if hit is not None:
            _MIN_IMAGE_OFFSETS_CACHE[cache_key] = _MIN_IMAGE_OFFSETS_CACHE.pop(cache_key)
            return hit.copy()

    if (G.shape != (3, 3) or not np.all(np.isfinite(G))
            or not np.allclose(G, G.T, rtol=1e-12, atol=0.0)):
        raise ValueError("min-image metric must be a finite symmetric 3x3 matrix")
    G = (G + G.T) / 2
    if np.linalg.eigvalsh(G)[0] <= 0:
        raise ValueError("min-image metric must be positive definite")
    if R < 0:
        raise ValueError("search_radius must be nonnegative")

    # Long double reduces cancellation at a nearly coincident Voronoi face.
    # The 3x3 adjugate also keeps the bound in that precision; NumPy's
    # general inverse currently drops long double back to float64.
    G = G.astype(np.longdouble)
    vertices = np.asarray(list(_it.product((-0.5, 0.5), repeat=3)),
                          dtype=np.longdouble)
    D = max(v @ G @ v for v in vertices)
    cof_diag = np.array([
        G[1, 1] * G[2, 2] - G[1, 2] ** 2,
        G[0, 0] * G[2, 2] - G[0, 2] ** 2,
        G[0, 0] * G[1, 1] - G[0, 1] ** 2,
    ], dtype=np.longdouble)
    determinant = (G[0, 0] * cof_diag[0]
                   - G[0, 1] * (G[0, 1] * G[2, 2] - G[0, 2] * G[1, 2])
                   + G[0, 2] * (G[0, 1] * G[1, 2] - G[0, 2] * G[1, 1]))
    if determinant <= 0 or np.any(cof_diag <= 0):
        raise ValueError("min-image metric is too ill-conditioned to bound images")
    radius_bound = np.longdouble(0.5) + np.sqrt(D * cof_diag / determinant)
    if (np.any(~np.isfinite(radius_bound))
            or np.any(radius_bound >= np.iinfo(np.int32).max - 2)
            or R >= np.iinfo(np.int32).max - 2):
        raise ValueError("min-image metric requires offsets beyond int32 range")
    radius = np.maximum(R, np.ceil(np.nextafter(
        radius_bound, np.longdouble(np.inf))).astype(np.int64))
    candidate_count = int(np.prod(2 * radius + 1, dtype=object))
    if candidate_count > 1_000_000:
        raise ValueError(
            "min-image metric requires more than one million translation "
            "candidates; use a reduced lattice basis")

    candidates = np.asarray(list(_it.product(*(
        range(-int(r), int(r) + 1) for r in radius))), dtype=np.longdouble)
    zero = np.all(candidates == 0, axis=1)
    Gn = candidates @ G
    q = np.sum(Gn * candidates, axis=1)
    # If zero dominates n throughout the cube, n cannot change the minimum.
    possible = zero | (q < np.sum(np.abs(Gn), axis=1))
    candidates, q = candidates[possible], q[possible]
    if len(candidates) > 10_000:
        raise ValueError(
            "min-image metric has more than 10000 potentially relevant "
            "translations; use a reduced lattice basis")

    keep = np.ones(len(candidates), dtype=bool)
    for i, n in enumerate(candidates):
        if np.all(n == 0):
            continue
        # The minimum of d_n²-d_m² over df in [-1/2,1/2]^3 is the
        # quadratic difference minus the L1 norm of G(n-m).
        min_difference = q[i] - q - np.sum(
            np.abs((n - candidates) @ G), axis=1)
        min_difference[i] = -np.inf
        if np.any(min_difference >= 0):
            keep[i] = False
    kept = candidates[keep].astype(np.int32)
    result = np.concatenate((np.zeros((1, 3), dtype=np.int32),
                             kept[np.any(kept != 0, axis=1)]), axis=0)
    if cache_key is not None:
        cached = result.copy()
        cached.flags.writeable = False
        _MIN_IMAGE_OFFSETS_CACHE[cache_key] = cached
        while len(_MIN_IMAGE_OFFSETS_CACHE) > _MIN_IMAGE_OFFSETS_CACHE_MAX:
            _MIN_IMAGE_OFFSETS_CACHE.pop(next(iter(_MIN_IMAGE_OFFSETS_CACHE)))
    return result


def _quadform_G(dx, dy, dz, g00, g01, g02, g11, g12, g22):
    """Fused d² = δ^T G δ (no K=3 GEMM)."""
    return (g00 * dx + g01 * dy + g02 * dz) * dx \
         + (g01 * dx + g11 * dy + g12 * dz) * dy \
         + (g02 * dx + g12 * dy + g22 * dz) * dz


def _quadform_G_vec(v, metric_tensor):
    """Fused ``v[..., i] G[i, j] v[..., j]`` via :func:`_quadform_G` (no einsum/GEMM)."""
    return _quadform_G(
        v[..., 0], v[..., 1], v[..., 2],
        metric_tensor[0, 0], metric_tensor[0, 1], metric_tensor[0, 2],
        metric_tensor[1, 1], metric_tensor[1, 2], metric_tensor[2, 2],
    )


def _matvec_3x3_T(vec, M):
    """Fused ``vec @ M.T`` via 3-component scalar FMA (no K=3 cuBLAS GEMM)."""
    v0, v1, v2 = vec[..., 0], vec[..., 1], vec[..., 2]
    o0 = v0 * M[0, 0] + v1 * M[0, 1] + v2 * M[0, 2]
    o1 = v0 * M[1, 0] + v1 * M[1, 1] + v2 * M[1, 2]
    o2 = v0 * M[2, 0] + v1 * M[2, 1] + v2 * M[2, 2]
    return jnp.stack((o0, o1, o2), axis=-1)


def _one_image_d2(positions, image_block, metric, offsets):
    """(P, C) squared min-image distance from ``positions`` (P, 3) to ONE
    symmetry image ``image_block`` (C, 3), unrolling ONLY ``offsets``."""
    g00, g01, g02 = metric[0, 0], metric[0, 1], metric[0, 2]
    g11, g12, g22 = metric[1, 1], metric[1, 2], metric[2, 2]
    dx0 = positions[:, None, 0] - image_block[None, :, 0]
    dx0 = dx0 - jnp.round(dx0)
    dy0 = positions[:, None, 1] - image_block[None, :, 1]
    dy0 = dy0 - jnp.round(dy0)
    dz0 = positions[:, None, 2] - image_block[None, :, 2]
    dz0 = dz0 - jnp.round(dz0)
    best = None
    for nx, ny, nz in offsets:
        d2 = _quadform_G(dx0 + nx, dy0 + ny, dz0 + nz,
                         g00, g01, g02, g11, g12, g22)
        best = d2 if best is None else jnp.minimum(best, d2)
    return best


def static_offsets(offsets) -> tuple[tuple[int, int, int], ...]:
    """The min-image offset table as a hashable static argument.

    The Lloyd kernels unroll the offsets (and the symmetry images) in
    Python, so XLA sees one elementwise graph and fuses the whole
    min-over-images distance into the argmin reduction that consumes it.
    A traced table forces a ``fori_loop`` instead, whose every trip
    re-reads and re-writes a materialised ``(P, c_block)`` buffer: on the
    148-atom MoS2/hBN grid that was ~4 s of HBM traffic per Lloyd step.
    """
    return tuple(tuple(int(v) for v in row)
                 for row in np.asarray(offsets).reshape(-1, 3))


def _images_d2(positions, images, metric, offsets):
    """(P, C) squared min-image distance from each point to the closest of
    ``S`` images of each of ``C`` centroids.

    ``positions`` (P, 3) and ``images`` (S, C, 3) are fractional;
    ``offsets`` is a :func:`static_offsets` tuple.  Single-image callers
    (``S == 1``) fuse directly into the consuming reduction; multi-image
    callers loop over ``s`` via ``lax.fori_loop`` so HLO never unrolls
    ``n_sym * len(offsets)``.
    """
    if images.shape[0] == 1:
        return _one_image_d2(positions, images[0], metric, offsets)

    def sym_body(s, best):
        d2 = _one_image_d2(positions, images[s], metric, offsets)
        return jnp.minimum(best, d2)

    init = jnp.full((positions.shape[0], images.shape[1]), jnp.inf,
                    dtype=metric.dtype)
    return lax.fori_loop(0, images.shape[0], sym_body, init)


def _row_min_argmin(values):
    """``(min, argmin)`` along axis 1 in ONE variadic reduction, so the
    fused distance producer is neither materialised nor evaluated twice.
    Ties go to the lowest column, as ``jnp.argmin``."""
    columns = lax.broadcasted_iota(jnp.int32, values.shape, 1)

    def pick(a, b):
        (av, ai), (bv, bi) = a, b
        take_a = (av < bv) | ((av == bv) & (ai < bi))
        return jnp.where(take_a, av, bv), jnp.where(take_a, ai, bi)

    return lax.reduce(
        (values, columns),
        (jnp.array(jnp.inf, values.dtype), jnp.array(values.shape[1], jnp.int32)),
        pick, (1,))


def _pbc_d2_static_offsets(
    positions_frac: jnp.ndarray,
    centroid_frac: jnp.ndarray,
    metric_tensor: jnp.ndarray,
    offsets: tuple[tuple[int, int, int], ...],
) -> jnp.ndarray:
    """(P,) min-image squared PBC distances with statically unrolled offsets."""
    dx0 = positions_frac[:, 0] - centroid_frac[0]
    dx0 = dx0 - jnp.round(dx0)
    dy0 = positions_frac[:, 1] - centroid_frac[1]
    dy0 = dy0 - jnp.round(dy0)
    dz0 = positions_frac[:, 2] - centroid_frac[2]
    dz0 = dz0 - jnp.round(dz0)
    g00, g01, g02 = metric_tensor[0, 0], metric_tensor[0, 1], metric_tensor[0, 2]
    g11, g12, g22 = metric_tensor[1, 1], metric_tensor[1, 2], metric_tensor[2, 2]
    best = jnp.full_like(dx0, jnp.inf)
    for nx, ny, nz in offsets:
        best = jnp.minimum(best, _quadform_G(
            dx0 + nx, dy0 + ny, dz0 + nz, g00, g01, g02, g11, g12, g22))
    return best


@jax.jit
def pbc_distance_sq_single(
    positions_frac: jnp.ndarray,
    centroid_frac: jnp.ndarray,
    metric_tensor: jnp.ndarray,
    offsets: jnp.ndarray,
) -> jnp.ndarray:
    """(P,) min-image squared PBC distances from positions to one centroid."""
    dx0 = positions_frac[:, 0] - centroid_frac[0]
    dx0 = dx0 - jnp.round(dx0)
    dy0 = positions_frac[:, 1] - centroid_frac[1]
    dy0 = dy0 - jnp.round(dy0)
    dz0 = positions_frac[:, 2] - centroid_frac[2]
    dz0 = dz0 - jnp.round(dz0)
    g00, g01, g02 = metric_tensor[0, 0], metric_tensor[0, 1], metric_tensor[0, 2]
    g11, g12, g22 = metric_tensor[1, 1], metric_tensor[1, 2], metric_tensor[2, 2]

    def body(i, best):
        nx, ny, nz = offsets[i, 0], offsets[i, 1], offsets[i, 2]
        return jnp.minimum(best, _quadform_G(
            dx0 + nx, dy0 + ny, dz0 + nz, g00, g01, g02, g11, g12, g22))

    return lax.fori_loop(0, offsets.shape[0], body, jnp.full_like(dx0, jnp.inf))


_DEFAULT_C_BLOCK = 128
"""C-chunk for the assignment scan.  The fused distance is reduced inside
its producer, so no ``(P, c_block)`` buffer exists; the block sets only the
number of scan trips (one kernel each)."""

_FP32_C_BLOCK = 512
"""Larger C-chunk used with ``fp32_dist=True`` (2x smaller positions/reps in
L2/registers and 4x fewer HBM passes over ``positions``)."""


def _nan_pad_blocks(centroids, n_c, c_block):
    """``(n_chunks, c_block, 3)`` blocks; NaN rows pad to a whole block and
    can never win (NaN propagates to the distance, which is masked to inf)."""
    n_chunks = (n_c + c_block - 1) // c_block
    n_padded = n_chunks * c_block
    if n_padded != n_c:
        pad = jnp.full((n_padded - n_c, 3), jnp.nan, dtype=centroids.dtype)
        centroids = jnp.concatenate([centroids, pad], axis=0)
    return centroids.reshape(n_chunks, c_block, 3)


def _scan_nearest(positions, blocks, block_d2, c_block, dtype):
    """Running nearest (d², label) over centroid blocks.

    ``block_d2(block)`` returns the (P, c_block) distances of one block;
    a block's winner replaces the running one only when strictly closer, so
    ties keep the lowest label.
    """
    def body(carry, block):
        best_d, best_c, chunk_idx = carry
        d2 = block_d2(block)
        local_d, local_c = _row_min_argmin(jnp.where(jnp.isnan(d2), jnp.inf, d2))
        better = local_d < best_d
        return (jnp.where(better, local_d, best_d),
                jnp.where(better, chunk_idx * c_block + local_c, best_c),
                chunk_idx + 1), None

    P = positions.shape[0]
    init = (jnp.full((P,), jnp.inf, dtype=dtype),
            jnp.zeros((P,), dtype=jnp.int32),
            jnp.int32(0))
    (best_d2, labels, _), _ = lax.scan(body, init, blocks, unroll=1)
    return best_d2, labels


@partial(jax.jit, static_argnames=['n_c', 'c_block', 'offsets'])
def assign_labels_chunked(
    positions_frac: jnp.ndarray,
    centroids_frac: jnp.ndarray,
    metric_tensor: jnp.ndarray,
    n_c: int,
    c_block: int = _DEFAULT_C_BLOCK,
    offsets: tuple = ((0, 0, 0),),
) -> jnp.ndarray:
    """(P,) int32 nearest-centroid labels under min-image distance.

    Chunked along C; ``offsets`` is a :func:`static_offsets` tuple.
    Centroids are NaN-padded to a multiple of ``c_block`` so any ``n_c``
    works.
    """
    _, labels = _scan_nearest(
        positions_frac, _nan_pad_blocks(centroids_frac, n_c, c_block),
        lambda block: _images_d2(positions_frac, block[None], metric_tensor,
                                 offsets),
        c_block, metric_tensor.dtype)
    return labels


# ─────────────────────────────────────────────────────────────────────────
# Orbit-aware nearest-rep assignment (phase 2)
# ─────────────────────────────────────────────────────────────────────────

@partial(jax.jit, static_argnames=['n_rep', 'c_block', 'offsets'])
def _assign_labels_orbit_nearest(
    positions: jnp.ndarray,
    reps: jnp.ndarray,
    metric: jnp.ndarray,
    n_rep: int,
    c_block: int = _DEFAULT_C_BLOCK,
    offsets: tuple = ((0, 0, 0),),
    Rinv: jnp.ndarray | None = None,
    tau: jnp.ndarray | None = None,
):
    """Orbit-aware nearest-rep ``(labels, best_d2)`` without materializing
    ``(P, n_sym)`` tie masks or unrolling ``n_sym`` in HLO.

    Inside each centroid-block scan step, ``min_c min_s d²(p, g_s(c))`` is
    evaluated as ``min_s (min_c d²(p, g_s(c)))`` using ``lax.fori_loop`` over
    ``s``: XLA fuses the single-op ``(P, c_block)`` distance straight into
    ``_row_min_argmin`` (zero ``(P, c_block)`` HBM buffer), HLO stays O(1) in
    ``n_sym``, and lexicographic ``(d, c)`` comparison preserves exact
    lowest-label tie-breaking.
    """
    if Rinv is None:
        Rinv = jnp.eye(3, dtype=jnp.int32)[None]
        tau = jnp.zeros((1, 3), dtype=positions.dtype)
    n_sym = Rinv.shape[0]
    reps_blocked = _nan_pad_blocks(reps, n_rep, c_block)
    P = positions.shape[0]
    inf_vec = jnp.full((P,), jnp.inf, dtype=metric.dtype)
    max_col = jnp.full((P,), c_block, dtype=jnp.int32)

    def block_step(carry, rep_chunk):
        best_d, best_c, chunk_idx = carry

        def sym_body(s, s_carry):
            s_d, s_c = s_carry
            img_s = _sym.r_action_forward_one(
                rep_chunk, Rinv[s], tau[s], wrap=False)
            d2_s = _one_image_d2(positions, img_s, metric, offsets)
            cand_d, cand_c = _row_min_argmin(
                jnp.where(jnp.isnan(d2_s), jnp.inf, d2_s))
            take = (cand_d < s_d) | ((cand_d == s_d) & (cand_c < s_c))
            return jnp.where(take, cand_d, s_d), jnp.where(take, cand_c, s_c)

        local_d, local_c = lax.fori_loop(
            0, n_sym, sym_body, (inf_vec, max_col))
        better = local_d < best_d
        return (jnp.where(better, local_d, best_d),
                jnp.where(better, chunk_idx * c_block + local_c, best_c),
                chunk_idx + 1), None

    init = (inf_vec, jnp.zeros((P,), dtype=jnp.int32), jnp.int32(0))
    (best_d2, labels, _), _ = lax.scan(block_step, init, reps_blocked, unroll=1)
    return labels, best_d2


# ─────────────────────────────────────────────────────────────────────────
# Min-image displacement (vector) + Lloyd update internals
# ─────────────────────────────────────────────────────────────────────────

def _min_image_d2_and_delta(delta, metric_tensor, offsets):
    """Return ``(best_d2, best_delta)`` over ``offsets`` in one fused pass."""
    delta = delta - jnp.round(delta)
    g00, g01, g02 = metric_tensor[0, 0], metric_tensor[0, 1], metric_tensor[0, 2]
    g11, g12, g22 = metric_tensor[1, 1], metric_tensor[1, 2], metric_tensor[2, 2]
    dx0, dy0, dz0 = delta[..., 0], delta[..., 1], delta[..., 2]
    best_d2, best_delta = jnp.full_like(dx0, jnp.inf), delta
    for nx, ny, nz in offsets:
        dxi, dyi, dzi = dx0 + nx, dy0 + ny, dz0 + nz
        d2_i = _quadform_G(dxi, dyi, dzi, g00, g01, g02, g11, g12, g22)
        better = d2_i < best_d2
        best_d2 = jnp.where(better, d2_i, best_d2)
        best_delta = jnp.where(better[..., None],
                               jnp.stack([dxi, dyi, dzi], axis=-1), best_delta)
    return best_d2, best_delta


def _min_image_delta(delta, metric_tensor, offsets):
    """The (..., 3) lattice image of ``delta`` minimising δ^T G δ;
    ``offsets`` is a :func:`static_offsets` tuple (first strict minimum)."""
    return _min_image_d2_and_delta(delta, metric_tensor, offsets)[1]


def _local_update_packed(positions_frac, centroids_frac, rho_flat,
                         labels, n_c, metric_tensor, offsets):
    """Fused per-centroid ``(n_c, 4) = [sum_wd, sum_w]`` in ONE ``segment_sum``."""
    delta = _min_image_delta(
        positions_frac - centroids_frac[labels], metric_tensor, offsets
    )
    packed = jnp.concatenate(
        [rho_flat[:, None] * delta, rho_flat[:, None]], axis=1
    )
    return jax.ops.segment_sum(packed, labels, num_segments=n_c)


def _row_min_with_ids(values, ids):
    """``(min, winning_id)`` along axis 1 with lowest-id tie-breaking."""
    def pick(a, b):
        (av, ai), (bv, bi) = a, b
        take_a = (av < bv) | ((av == bv) & (ai < bi))
        return jnp.where(take_a, av, bv), jnp.where(take_a, ai, bi)

    return lax.reduce(
        (values, ids),
        (jnp.array(jnp.inf, values.dtype),
         jnp.array(np.iinfo(np.int32).max, jnp.int32)),
        pick, (1,),
    )


_CELL_LIST_MIN_C = 1_000_000
"""Activate periodic spatial cell-list assignment when effective centroid count >= this.

Kept above normal production centroid counts (<= ~10^5) because on 2D slabs with
vacuum (e.g. MoS2 supercells), centroids concentrate into a thin z-slab, driving
cell occupancy up and forcing vacuum points into the fallback scan (~100-350x
slower than vectorized dense assignment on GPU). Explicit ``cell_list_min_c=``
callers and unit tests still exercise the exact periodic cell-list path."""

_CELL_LIST_MAX_CELLS = 8192
_CELL_LIST_P_BLOCK = 2048
_CELL_LIST_S_BLK = 16
_CELL_LIST_MAX_PATCH = 2048


def _cell_list_dims(
    metric_np: np.ndarray | None,
    n_tot: int,
    *,
    min_c: int = _CELL_LIST_MIN_C,
) -> tuple[int, int, int] | None:
    """Choose periodic cell-list grid ``(B0, B1, B2)`` or ``None`` if below threshold."""
    n_tot_i = int(n_tot)
    if n_tot_i < int(min_c):
        return None
    target_cells = max(1, min(_CELL_LIST_MAX_CELLS, n_tot_i // 24))
    if metric_np is None:
        b = max(4, min(20, int(np.rint(target_cells ** (1.0 / 3.0)))))
        dims = [b, b, b]
    else:
        g_inv_diag = np.diag(np.linalg.inv(np.asarray(metric_np, dtype=np.float64)))
        heights = 1.0 / np.sqrt(np.maximum(g_inv_diag, 1e-30))
        scale = (float(target_cells) / float(np.prod(heights))) ** (1.0 / 3.0)
        dims = [max(1, int(np.rint(float(h) * scale))) for h in heights]
    while dims[0] * dims[1] * dims[2] > _CELL_LIST_MAX_CELLS:
        ax = int(np.argmax(dims))
        dims[ax] = max(1, dims[ax] - 1)
    if max(dims) < 4:
        return None
    return (int(dims[0]), int(dims[1]), int(dims[2]))


def _assign_labels_cell_list_with_d2(
    positions: jnp.ndarray,
    centers: jnp.ndarray,
    center_ids: jnp.ndarray,
    metric: jnp.ndarray,
    *,
    cell_grid: tuple[int, int, int],
    offsets: tuple[tuple[int, int, int], ...],
    full_scan_fn,
    max_cell_cap: int | None = None,
    max_patch: int = _CELL_LIST_MAX_PATCH,
):
    """Exact periodic 27-neighbor CSR cell-list nearest assignment with certified fallback.

    Returns ``(labels, best_d2)`` matching ``full_scan_fn(positions)`` exactly
    (including lowest-label tie-breaking) on arbitrary skewed/hex/triclinic cells.
    """
    P = int(positions.shape[0])
    n_tot = int(centers.shape[0])
    dtype = metric.dtype
    if P == 0:
        return jnp.zeros((0,), dtype=jnp.int32), jnp.zeros((0,), dtype=dtype)

    B0, B1, B2 = (int(v) for v in cell_grid)
    n_cells = B0 * B1 * B2
    cap_limit = (max(512, n_tot // 8) if max_cell_cap is None
                 else max(1, int(max_cell_cap)))

    c_wrap = centers % 1.0
    c_ix = jnp.clip(jnp.floor(c_wrap[:, 0] * B0).astype(jnp.int32), 0, B0 - 1)
    c_iy = jnp.clip(jnp.floor(c_wrap[:, 1] * B1).astype(jnp.int32), 0, B1 - 1)
    c_iz = jnp.clip(jnp.floor(c_wrap[:, 2] * B2).astype(jnp.int32), 0, B2 - 1)
    cid = (c_ix * B1 + c_iy) * B2 + c_iz

    order = jnp.argsort(cid)
    cid_sorted = cid[order]
    c_sorted = centers[order]
    id_sorted = center_ids[order]
    counts = jnp.bincount(cid_sorted, length=n_cells)
    ends = jnp.cumsum(counts)
    starts = ends - counts
    max_count = jnp.max(counts)
    overflow = max_count > jnp.int32(cap_limit)

    g_inv_diag = jnp.diag(jnp.linalg.inv(metric.astype(jnp.float64)))
    r_safe_terms = [
        1.0 / (float(b_dim) ** 2 * g_inv_diag[ax])
        for ax, b_dim in enumerate((B0, B1, B2))
        if b_dim >= 4
    ]
    r_safe_sq = r_safe_terms[0]
    for term in r_safe_terms[1:]:
        r_safe_sq = jnp.minimum(r_safe_sq, term)
    margin = 0.999 if dtype == jnp.float32 else (1.0 - 1e-12)
    r_safe_sq_eff = (margin * r_safe_sq).astype(dtype)

    nbr_list = tuple(
        (ox, oy, oz)
        for ox in ((-1, 0, 1) if B0 >= 4 else tuple(range(B0)))
        for oy in ((-1, 0, 1) if B1 >= 4 else tuple(range(B1)))
        for oz in ((-1, 0, 1) if B2 >= 4 else tuple(range(B2)))
    )
    nbr_arr = jnp.asarray(nbr_list, dtype=jnp.int32)
    n_nbr = len(nbr_list)

    p_block = max(1, min(P, _CELL_LIST_P_BLOCK))
    pad_p = (-P) % p_block
    pos_pad = (
        jnp.concatenate([positions, jnp.zeros((pad_p, 3), dtype=positions.dtype)], axis=0)
        if pad_p else positions
    ).reshape(-1, p_block, 3)

    g00, g01, g02 = metric[0, 0], metric[0, 1], metric[0, 2]
    g11, g12, g22 = metric[1, 1], metric[1, 2], metric[2, 2]
    s_blk = _CELL_LIST_S_BLK
    rel_iota = jnp.arange(s_blk, dtype=jnp.int32)
    last_center = jnp.int32(max(0, n_tot - 1))

    def _run_cell_scan(_):
        def p_chunk_step(_carry, pos_blk):
            p_wrap = pos_blk % 1.0
            px = jnp.clip(jnp.floor(p_wrap[:, 0] * B0).astype(jnp.int32), 0, B0 - 1)
            py = jnp.clip(jnp.floor(p_wrap[:, 1] * B1).astype(jnp.int32), 0, B1 - 1)
            pz = jnp.clip(jnp.floor(p_wrap[:, 2] * B2).astype(jnp.int32), 0, B2 - 1)

            init_d = jnp.full((p_block,), jnp.inf, dtype=dtype)
            init_id = jnp.zeros((p_block,), dtype=jnp.int32)

            def nbr_body(ni, n_carry):
                best_d, best_id = n_carry
                nx = (px + nbr_arr[ni, 0]) % B0
                ny = (py + nbr_arr[ni, 1]) % B1
                nz = (pz + nbr_arr[ni, 2]) % B2
                ncid = (nx * B1 + ny) * B2 + nz
                n_start = starts[ncid]
                n_cnt = counts[ncid]
                max_cnt = jnp.max(n_cnt)

                def tile_cond(st):
                    return st[0] < max_cnt

                def tile_body(st):
                    s0, cur_d, cur_id = st
                    rel = s0 + rel_iota
                    valid = rel[None, :] < n_cnt[:, None]
                    slot = jnp.minimum(n_start[:, None] + rel[None, :], last_center)
                    cand_pos = c_sorted[slot]
                    cand_id = id_sorted[slot]
                    dx0 = pos_blk[:, None, 0] - cand_pos[:, :, 0]
                    dx0 = dx0 - jnp.round(dx0)
                    dy0 = pos_blk[:, None, 1] - cand_pos[:, :, 1]
                    dy0 = dy0 - jnp.round(dy0)
                    dz0 = pos_blk[:, None, 2] - cand_pos[:, :, 2]
                    dz0 = dz0 - jnp.round(dz0)
                    d2 = None
                    for ox_m, oy_m, oz_m in offsets:
                        d2_o = _quadform_G(
                            dx0 + ox_m, dy0 + oy_m, dz0 + oz_m,
                            g00, g01, g02, g11, g12, g22,
                        )
                        d2 = d2_o if d2 is None else jnp.minimum(d2, d2_o)
                    d2 = jnp.where(valid, d2, jnp.inf)
                    tile_d, tile_id = _row_min_with_ids(d2, cand_id)
                    take = (tile_d < cur_d) | ((tile_d == cur_d) & (tile_id < cur_id))
                    return (
                        s0 + jnp.int32(s_blk),
                        jnp.where(take, tile_d, cur_d),
                        jnp.where(take, tile_id, cur_id),
                    )

                _, best_d, best_id = lax.while_loop(
                    tile_cond, tile_body, (jnp.int32(0), best_d, best_id),
                )
                return best_d, best_id

            blk_d, blk_id = lax.fori_loop(0, n_nbr, nbr_body, (init_d, init_id))
            return None, (blk_d, blk_id)

        _, (all_d, all_id) = lax.scan(p_chunk_step, None, pos_pad, unroll=1)
        cell_d2 = all_d.reshape(-1)[:P]
        cell_lbl = all_id.reshape(-1)[:P]

        uncert = (~jnp.isfinite(cell_d2)) | (cell_d2 >= r_safe_sq_eff)
        n_uncert = jnp.sum(uncert)
        patch_cap = max(1, min(P, int(max_patch)))

        def _patch_uncert(_u):
            u_idx = jnp.nonzero(uncert, size=patch_cap, fill_value=0)[0]
            u_lbl, u_d2 = full_scan_fn(positions[u_idx])
            valid_u = jnp.arange(patch_cap, dtype=jnp.int32) < n_uncert
            safe_idx = jnp.where(valid_u, u_idx, jnp.int32(P))
            patched_lbl = cell_lbl.at[safe_idx].set(u_lbl, mode="drop")
            patched_d2 = cell_d2.at[safe_idx].set(u_d2, mode="drop")
            return patched_lbl, patched_d2

        def _handle_uncert(_u):
            return lax.cond(
                n_uncert <= jnp.int32(patch_cap),
                _patch_uncert,
                lambda _f: full_scan_fn(positions),
                operand=None,
            )

        return lax.cond(
            n_uncert == jnp.int32(0),
            lambda _k: (cell_lbl, cell_d2),
            _handle_uncert,
            operand=None,
        )

    return lax.cond(
        overflow,
        lambda _f: full_scan_fn(positions),
        _run_cell_scan,
        operand=None,
    )


def _orbit_local_update_packed_fused(positions, reps, rho, labels, best_d2,
                                     n_rep, metric, offsets, R, Rinv, tau,
                                     tie_tol: float = 1e-10):
    """Orbit-aware accumulator with on-the-fly tie detection (ZERO ``(P, n_sym)``
    ``tie_mask`` allocation and ONE symmetry pass whether ``best_d2`` is supplied
    or ``None``).

    For each symmetry op ``s``, computes ``(d2_s, delta_image)`` in a single
    fused pass, checks ties on the fly, folds back via scalar-FMA
    ``_matvec_3x3_T(delta_image, R[s])``, and accumulates only ``(P, 3)``
    ``sum_delta_rep`` and ``(P,)`` ``n_tied`` before one
    ``jax.ops.segment_sum(..., num_segments=n_rep)``.  When ``best_d2`` is
    ``None`` (e.g. ``fp32_dist=True`` assignment), tracks ``cur_best`` alongside
    ``(sum_delta_rep, n_tied)`` in ONE ``lax.fori_loop(0, n_sym)`` pass so
    tie-averaging and centroid updates stay 100% FP64 exact at half the cost.
    """
    n_sym = R.shape[0]
    P = positions.shape[0]
    rep_per_point = reps[labels]                                # (P, 3)

    if best_d2 is None:
        def sym_body_single_pass(s, carry):
            cur_best, sum_delta_rep, n_tied = carry
            image_p = _sym.r_action_forward_one(                # (P, 3)
                rep_per_point, Rinv[s], tau[s], wrap=False)
            d2_s, delta_image = _min_image_d2_and_delta(
                positions - image_p, metric, offsets)
            delta_rep = _matvec_3x3_T(delta_image, R[s])        # (P, 3) fold-back
            strictly_better = (~jnp.isfinite(cur_best)) | (d2_s < cur_best - tie_tol)
            is_tied = (~strictly_better) & (d2_s <= cur_best + tie_tol)
            new_best = jnp.where(
                strictly_better, d2_s,
                jnp.where(is_tied, jnp.minimum(cur_best, d2_s), cur_best),
            )
            new_sum = jnp.where(
                strictly_better[:, None], delta_rep,
                jnp.where(is_tied[:, None], sum_delta_rep + delta_rep, sum_delta_rep),
            )
            one = jnp.ones((P,), dtype=rho.dtype)
            new_cnt = jnp.where(
                strictly_better, one,
                jnp.where(is_tied, n_tied + one, n_tied),
            )
            return new_best, new_sum, new_cnt

        _, sum_delta_rep, n_tied = lax.fori_loop(
            0, n_sym, sym_body_single_pass,
            (
                jnp.full((P,), jnp.inf, dtype=metric.dtype),
                jnp.zeros((P, 3), dtype=rho.dtype),
                jnp.zeros((P,), dtype=rho.dtype),
            ),
        )
    else:
        def sym_body(s, carry):
            sum_delta_rep, n_tied = carry
            image_p = _sym.r_action_forward_one(                # (P, 3)
                rep_per_point, Rinv[s], tau[s], wrap=False)
            d2_s, delta_image = _min_image_d2_and_delta(
                positions - image_p, metric, offsets)
            tied = (d2_s <= best_d2 + tie_tol).astype(rho.dtype)  # (P,)
            delta_rep = _matvec_3x3_T(delta_image, R[s])        # (P, 3) fold-back
            return (sum_delta_rep + tied[:, None] * delta_rep,
                    n_tied + tied)

        sum_delta_rep, n_tied = lax.fori_loop(
            0, n_sym, sym_body,
            (jnp.zeros((P, 3), dtype=rho.dtype), jnp.zeros((P,), dtype=rho.dtype)),
        )
    inv_n_tied = jnp.where(n_tied > 0, 1.0 / n_tied, 0.0)
    point_wd = (rho * inv_n_tied)[:, None] * sum_delta_rep
    point_w = jnp.where(n_tied > 0, rho, jnp.zeros((), dtype=rho.dtype))
    packed = jnp.concatenate([point_wd, point_w[:, None]], axis=1)
    return jax.ops.segment_sum(packed, labels, num_segments=n_rep)


def _finalize_update(centroids_frac, sum_weighted_delta, sum_weights,
                     metric_tensor, offsets):
    """Weighted-mean update, wrap to [0, 1), min-image movement²."""
    avg_delta = jnp.where(
        sum_weights[:, None] > 0,
        sum_weighted_delta / jnp.maximum(sum_weights[:, None], 1e-10),
        0.0,
    )
    new_centroids_frac = (centroids_frac + avg_delta) % 1.0
    move = _min_image_delta(new_centroids_frac - centroids_frac,
                            metric_tensor, offsets)
    movement_sq = _quadform_G_vec(move, metric_tensor)
    return new_centroids_frac, movement_sq


def _orbit_finalize_update(reps, sum_wd, sum_w, metric, offsets, Rinv, tau):
    """Orbit-aware finalize: same weighted-mean step as ``_finalize_update``,
    plus canonicalisation of every new rep (so reps don't chatter between
    equivalent orbit members from one Lloyd iteration to the next).

    Movement² is measured between the OLD rep and the canonicalised NEW
    rep in the rep frame (min-image distance). This is the right thing
    for convergence: if the rep just hops to a different orbit member,
    canonicalisation puts it back, and movement² is tiny.
    """
    avg_delta = jnp.where(
        sum_w[:, None] > 0,
        sum_wd / jnp.maximum(sum_w[:, None], 1e-10),
        0.0,
    )
    new_reps = (reps + avg_delta) % 1.0

    # Canonicalise all reps in one direct call (no per-rep vmap wrapper).
    canon = _sym.canonicalize_orbit(new_reps, Rinv, tau)

    move = _min_image_delta(canon - reps, metric, offsets)
    movement_sq = _quadform_G_vec(move, metric)
    return canon, movement_sq


# ─────────────────────────────────────────────────────────────────────────
# One Lloyd iteration, on this rank's slice of the grid
# ─────────────────────────────────────────────────────────────────────────

def _lloyd_step(positions, centroids, rho, metric, offsets,
                n_c, c_block, grid_axis, *,
                positions_f32=None, metric_f32=None,
                cell_grid: tuple[int, int, int] | None = None):
    """Assign → accumulate → move, with ONE packed ``(n_c, 4)`` grid psum."""
    use_f32 = positions_f32 is not None and metric_f32 is not None
    pos_d = positions_f32 if use_f32 else positions
    cen_d = centroids.astype(jnp.float32) if use_f32 else centroids
    met_d = metric_f32 if use_f32 else metric
    if cell_grid is not None:
        def _full(pts):
            d2, lbl = _scan_nearest(
                pts, _nan_pad_blocks(cen_d, n_c, c_block),
                lambda block: _images_d2(pts, block[None], met_d, offsets),
                c_block, met_d.dtype,
            )
            return lbl, d2

        labels, _ = _assign_labels_cell_list_with_d2(
            pos_d, cen_d, jnp.arange(n_c, dtype=jnp.int32), met_d,
            cell_grid=cell_grid, offsets=offsets, full_scan_fn=_full,
        )
    else:
        labels = assign_labels_chunked(
            pos_d, cen_d, met_d, n_c, c_block=c_block, offsets=offsets,
        )
    local_packed = _local_update_packed(
        positions, centroids, rho, labels, n_c, metric, offsets,
    )
    global_packed = dist.sum_over_grid(local_packed, grid_axis)
    return _finalize_update(
        centroids,
        global_packed[:, :3],
        global_packed[:, 3],
        metric, offsets,
    )


def _orbit_lloyd_step(positions, reps, rho, metric, offsets,
                      R, Rinv, tau, n_rep, c_block, grid_axis, *,
                      positions_f32=None, metric_f32=None,
                      Rinv_f32=None, tau_f32=None,
                      cell_grid: tuple[int, int, int] | None = None):
    """Sym-aware Lloyd step: zero ``(P, n_sym)`` tie_mask, 1 fused ``segment_sum``
    + 1 packed ``(n_rep, 4)`` psum."""
    use_f32 = positions_f32 is not None and metric_f32 is not None
    pos_d = positions_f32 if use_f32 else positions
    rep_d = reps.astype(jnp.float32) if use_f32 else reps
    met_d = metric_f32 if use_f32 else metric
    rinv_d = Rinv_f32 if use_f32 else Rinv
    tau_d = tau_f32 if use_f32 else tau
    if cell_grid is not None:
        n_sym = R.shape[0]
        unfolded = jax.vmap(
            lambda r_s, t_s: _sym.r_action_forward_one(rep_d, r_s, t_s, wrap=True)
        )(rinv_d, tau_d).reshape(n_sym * n_rep, 3)
        rep_ids = jnp.tile(jnp.arange(n_rep, dtype=jnp.int32), n_sym)

        def _full_orbit(pts):
            return _assign_labels_orbit_nearest(
                pts, rep_d, met_d, n_rep,
                c_block=c_block, offsets=offsets, Rinv=rinv_d, tau=tau_d,
            )

        labels, cell_d2 = _assign_labels_cell_list_with_d2(
            pos_d, unfolded, rep_ids, met_d,
            cell_grid=cell_grid, offsets=offsets, full_scan_fn=_full_orbit,
        )
        best_d2 = None if use_f32 else cell_d2
    elif use_f32:
        labels, _ = _assign_labels_orbit_nearest(
            pos_d, rep_d, met_d, n_rep,
            c_block=c_block, offsets=offsets, Rinv=rinv_d, tau=tau_d,
        )
        best_d2 = None
    else:
        labels, best_d2 = _assign_labels_orbit_nearest(
            pos_d, rep_d, met_d, n_rep, c_block=c_block,
            offsets=offsets, Rinv=rinv_d, tau=tau_d,
        )
    local_packed = _orbit_local_update_packed_fused(
        positions, reps, rho, labels, best_d2,
        n_rep, metric, offsets, R, Rinv, tau,
    )
    global_packed = dist.sum_over_grid(local_packed, grid_axis)
    return _orbit_finalize_update(
        reps,
        global_packed[:, :3],
        global_packed[:, 3],
        metric, offsets, Rinv, tau,
    )


# ─────────────────────────────────────────────────────────────────────────
# Full Lloyd loop — iterates to convergence on device
# ─────────────────────────────────────────────────────────────────────────

_LLOYD_LOOP_CACHE: dict = {}
_LLOYD_LOOP_CACHE_MAX = 16


def make_lloyd_loop(
    mesh,
    n_c: int,
    max_steps: int,
    tolerance: float,
    offsets,
    *,
    R=None, Rinv=None, tau=None,
    R_dev=None, Rinv_dev=None, tau_dev=None,
    metric_np: np.ndarray | None = None,
    c_block: int = _DEFAULT_C_BLOCK,
    mesh_axis: str | tuple[str, ...] = 'x',
    fp32_dist: bool = False,
    cell_list_min_c: int = _CELL_LIST_MIN_C,
):
    """Lloyd iteration to ``max(movement) < tolerance`` or ``max_steps``.

    ``(R, Rinv, tau)`` select the **orbit-aware** step, in which centroids
    are orbit representatives and every point's contribution is folded
    back to the rep frame through the minimising symmetry image; without
    them each centroid is a literal point.

    ``max_steps``, ``tolerance``, and ``(R, Rinv, tau)`` are passed as traced
    operands so the compiled loop in ``_LLOYD_LOOP_CACHE`` pins ZERO device
    arrays and compiles ONCE across varying ``max_steps`` / ``tolerance``!
    """
    n_c = int(n_c)
    max_steps_i = int(max_steps)
    tol_f = float(tolerance)
    c_block = int(c_block)
    use_f32 = bool(fp32_dist)
    offsets_t = offsets if isinstance(offsets, tuple) else static_offsets(offsets)
    axis_key = (mesh_axis,) if isinstance(mesh_axis, str) else tuple(mesh_axis)
    orbit_aware = (R is not None) or (R_dev is not None)
    if orbit_aware:
        if (R is None and R_dev is None) or (Rinv is None and Rinv_dev is None) or (tau is None and tau_dev is None):
            raise ValueError("orbit mode requires all of (R, Rinv, tau)")
        n_sym = int(R_dev.shape[0]) if R_dev is not None else int(np.asarray(R).shape[0])
        n_eff = n_c * n_sym if n_c >= 256 else 0
    else:
        n_sym = 0
        n_eff = n_c
    cell_grid = _cell_list_dims(metric_np, n_eff, min_c=int(cell_list_min_c))

    cache_key = (mesh, n_c, offsets_t, c_block, axis_key, orbit_aware, use_f32, cell_grid)
    compiled = _LLOYD_LOOP_CACHE.get(cache_key)
    if compiled is not None:
        _LLOYD_LOOP_CACHE[cache_key] = _LLOYD_LOOP_CACHE.pop(cache_key)
    else:
        if orbit_aware:
            def iterate(positions, centroids, rho, metric,
                        max_steps_d, tol_sq_d, R_d, Rinv_d, tau_d):
                pos_f32 = positions.astype(jnp.float32) if use_f32 else None
                met_f32 = metric.astype(jnp.float32) if use_f32 else None
                rinv_f32 = Rinv_d.astype(jnp.float32) if use_f32 else None
                tau_f32 = tau_d.astype(jnp.float32) if use_f32 else None

                def not_converged(state):
                    _, step, max_mv_sq = state
                    return (step < max_steps_d) & (max_mv_sq >= tol_sq_d)

                def step_once(state):
                    c, step, _ = state
                    new_c, movement_sq = _orbit_lloyd_step(
                        positions, c, rho, metric, offsets_t,
                        R_d, Rinv_d, tau_d, n_c, c_block, mesh_axis,
                        positions_f32=pos_f32, metric_f32=met_f32,
                        Rinv_f32=rinv_f32, tau_f32=tau_f32,
                        cell_grid=cell_grid,
                    )
                    return new_c, step + 1, jnp.max(movement_sq)

                return lax.while_loop(
                    not_converged, step_once,
                    (centroids, jnp.int32(0), jnp.float64(jnp.inf)),
                )

            compiled = dist.grid_parallel_loop(
                mesh, iterate, grid_axis=mesh_axis, who="make_lloyd_loop",
                extra_replicated_ndims=(0, 0, 3, 3, 2),
            )
        else:
            def iterate(positions, centroids, rho, metric, max_steps_d, tol_sq_d):
                pos_f32 = positions.astype(jnp.float32) if use_f32 else None
                met_f32 = metric.astype(jnp.float32) if use_f32 else None

                def not_converged(state):
                    _, step, max_mv_sq = state
                    return (step < max_steps_d) & (max_mv_sq >= tol_sq_d)

                def step_once(state):
                    c, step, _ = state
                    new_c, movement_sq = _lloyd_step(
                        positions, c, rho, metric, offsets_t,
                        n_c, c_block, mesh_axis,
                        positions_f32=pos_f32, metric_f32=met_f32,
                        cell_grid=cell_grid,
                    )
                    return new_c, step + 1, jnp.max(movement_sq)

                return lax.while_loop(
                    not_converged, step_once,
                    (centroids, jnp.int32(0), jnp.float64(jnp.inf)),
                )

            compiled = dist.grid_parallel_loop(
                mesh, iterate, grid_axis=mesh_axis, who="make_lloyd_loop",
                extra_replicated_ndims=(0, 0),
            )
        _LLOYD_LOOP_CACHE[cache_key] = compiled
        while len(_LLOYD_LOOP_CACHE) > _LLOYD_LOOP_CACHE_MAX:
            _LLOYD_LOOP_CACHE.pop(next(iter(_LLOYD_LOOP_CACHE)))

    R_host = None if (not orbit_aware or R_dev is not None) else np.ascontiguousarray(R, dtype=np.int32)
    Rinv_host = None if (not orbit_aware or Rinv_dev is not None) else np.ascontiguousarray(Rinv, dtype=np.int32)
    tau_host = None if (not orbit_aware or tau_dev is not None) else np.ascontiguousarray(tau, dtype=np.float64)

    def _run_lloyd(positions, centroids, rho, metric):
        max_steps_d = dist.place(np.int32(max_steps_i), mesh)
        tol_sq_d = dist.place(np.float64(tol_f * tol_f), mesh)
        if orbit_aware:
            R_use = R_dev if R_dev is not None else dist.place(R_host, mesh)
            Rinv_use = Rinv_dev if Rinv_dev is not None else dist.place(Rinv_host, mesh)
            tau_use = tau_dev if tau_dev is not None else dist.place(tau_host, mesh)
            return compiled(
                positions, centroids, rho, metric,
                max_steps_d, tol_sq_d, R_use, Rinv_use, tau_use,
            )
        return compiled(positions, centroids, rho, metric, max_steps_d, tol_sq_d)

    _run_lloyd._compiled = compiled
    _run_lloyd._cache_key = cache_key
    return _run_lloyd


# ─────────────────────────────────────────────────────────────────────────
# k-means++ init (Gumbel-max sampling, one fori_loop)
# ─────────────────────────────────────────────────────────────────────────

def _gumbel_scores(log_weights: jnp.ndarray, key) -> jnp.ndarray:
    """Categorical Gumbel scores; ``-inf`` weights cannot win."""
    n = log_weights.shape[0]
    eps = jnp.finfo(log_weights.dtype).tiny
    u = jax.random.uniform(key, (n,), dtype=log_weights.dtype,
                           minval=eps, maxval=1.0 - eps)
    return log_weights + (-jnp.log(-jnp.log(u)))


def _orbit_distance_sq(positions, rep, metric, offsets, Rinv, tau):
    """(P,) min-image squared distance from positions to the ORBIT of rep.

    Uses statically unrolled ``offsets`` (no nested ``fori_loop`` or inner
    ``@jax.jit`` call boundary) when ``offsets`` is a static tuple.
    """
    use_static = isinstance(offsets, tuple)

    def body(s, best):
        image = _sym.r_action_forward_one(rep, Rinv[s], tau[s], wrap=True)
        d2 = (_pbc_d2_static_offsets(positions, image, metric, offsets)
              if use_static
              else pbc_distance_sq_single(positions, image, metric, offsets))
        return jnp.minimum(best, d2)

    return lax.fori_loop(
        0, Rinv.shape[0], body, jnp.full((positions.shape[0],), jnp.inf)
    )


def _canonicalize_rep(rep, Rinv, tau):
    """Lex-smallest member of rep's orbit. Thin wrapper around
    ``symmetry_maps.canonicalize_orbit`` for the single-rep case."""
    return _sym.canonicalize_orbit(rep[None, :], Rinv, tau)[0]


@partial(jax.jit, static_argnames=['n_c', 'offsets', 'n_logical', 'mesh', 'mesh_axis'])
def _kmeans_pp_init_static(
    positions_frac: jnp.ndarray,
    rho_flat: jnp.ndarray,
    metric_tensor: jnp.ndarray,
    n_c: int,
    key,
    offsets: tuple[tuple[int, int, int], ...],
    Rinv: jnp.ndarray | None = None,
    tau: jnp.ndarray | None = None,
    n_logical: int | None = None,
    mesh=None,
    mesh_axis: str | tuple[str, ...] = ('x', 'y'),
) -> jnp.ndarray:
    """Single compiled k-means++ device loop with statically unrolled offsets."""
    orbit_aware = Rinv is not None
    if not orbit_aware:
        Rinv = jnp.eye(3, dtype=jnp.int32)[None]
        tau = jnp.zeros((1, 3), dtype=positions_frac.dtype)

    dtype = positions_frac.dtype
    tiny = jnp.finfo(dtype).tiny
    rho_d = rho_flat.astype(dtype)
    logical = (
        (jnp.arange(rho_flat.shape[0]) < n_logical)
        if n_logical is not None
        else jnp.ones(rho_flat.shape, dtype=bool)
    )
    valid_rho = logical & (rho_d > 0.0)
    any_pos = jnp.any(valid_rho)
    log_rho = jnp.where(
        any_pos,
        jnp.where(valid_rho, jnp.log(jnp.maximum(rho_d, tiny)), -jnp.inf),
        jnp.where(logical, 0.0, -jnp.inf),
    )

    key, sub = jax.random.split(key)

    def point(log_weights, draw_key):
        scores = _gumbel_scores(log_weights, draw_key)
        return (positions_frac[jnp.argmax(scores)] if mesh is None else
                dist.grid_argmax(positions_frac, scores, mesh, mesh_axis))

    first_cent = point(log_rho, sub)
    if orbit_aware:
        first_cent = _canonicalize_rep(first_cent, Rinv, tau)
    centroids = jnp.zeros((n_c, 3), dtype=dtype).at[0].set(first_cent)
    min_d2 = _orbit_distance_sq(
        positions_frac, first_cent, metric_tensor, offsets, Rinv, tau
    )

    def body(c_idx, state):
        centroids, min_d2, key = state
        key, sub = jax.random.split(key)
        log_w = jnp.log(jnp.maximum(min_d2, tiny)) + log_rho
        new_cent = point(log_w, sub)
        if orbit_aware:
            new_cent = _canonicalize_rep(new_cent, Rinv, tau)
        centroids = centroids.at[c_idx].set(new_cent)
        d2_new = _orbit_distance_sq(
            positions_frac, new_cent, metric_tensor, offsets, Rinv, tau
        )
        return centroids, jnp.minimum(min_d2, d2_new), key

    centroids, _, _ = lax.fori_loop(1, n_c, body, (centroids, min_d2, key))
    return centroids


def kmeans_pp_init(
    positions_frac: jnp.ndarray,
    rho_flat: jnp.ndarray,
    metric_tensor: jnp.ndarray,
    n_c: int,
    key,
    offsets=None,
    Rinv: jnp.ndarray | None = None,
    tau: jnp.ndarray | None = None,
    n_logical: int | None = None,
    mesh=None,
    mesh_axis: str | tuple[str, ...] = ('x', 'y'),
) -> jnp.ndarray:
    """Density-weighted k-means++ init with statically unrolled PBC offsets.

    Accepts ``offsets`` as a static tuple (preferred — zero host sync) or array
    (converted once outside the compiled ``n_c`` loop).  Zero per-point Python
    syncs inside the draw loop.
    """
    offsets_t = (((0, 0, 0),) if offsets is None
                 else (offsets if isinstance(offsets, tuple)
                       else static_offsets(offsets)))
    return _kmeans_pp_init_static(
        positions_frac, rho_flat, metric_tensor, int(n_c), key,
        offsets_t, Rinv=Rinv, tau=tau, n_logical=n_logical,
        mesh=mesh, mesh_axis=mesh_axis,
    )


# ─────────────────────────────────────────────────────────────────────────
# Driver
# ─────────────────────────────────────────────────────────────────────────

def _pick_c_block(n_c: int, preferred: int = _DEFAULT_C_BLOCK) -> int:
    """C-chunk for the assignment scan: ``min(preferred, n_c)``. NaN padding
    handles the non-divisor case so we keep the CUDA-friendly default."""
    return min(preferred, n_c)


@partial(jax.jit, static_argnames=('n_c',))
def _weighted_random_indices(rho_flat, key, *, n_c):
    """Draw the existing weighted seeds in one compiled program."""
    total = jnp.sum(rho_flat)
    probability = jnp.where(
        total > 0.0,
        rho_flat / jnp.where(total > 0.0, total, 1.0),
        1.0 / float(rho_flat.shape[0]),
    )
    return jax.random.choice(
        key, rho_flat.shape[0], shape=(n_c,), p=probability, replace=False)


@dataclass
class PreparedKMeansGrid:
    """Reusable device-resident grid, metric, and symmetry tables for k-means.

    Created once via :func:`prepare_kmeans_grid` and passed to repeated
    :func:`weighted_kmeans_jax` calls (multi-start seeds, growth rounds) so
    the FFT grid and orbit-reduced points are uploaded once instead of per
    call.  Call :meth:`release` once done to free all owned device buffers.
    """
    offsets: tuple[tuple[int, int, int], ...]
    metric_tensor: jax.Array
    reduced: tuple[np.ndarray, np.ndarray] | None
    use_orbit_init: bool
    need_full_grid: bool
    positions: jax.Array | None
    rho_flat: jax.Array | None
    grid: object
    lloyd_positions: jax.Array
    lloyd_rho: jax.Array
    lloyd_grid: object
    init_positions: jax.Array
    init_rho: jax.Array
    init_grid: object
    n_grid_logical: int
    n_grid_padded: int
    orbit_aware: bool
    shape: tuple[int, int, int]
    R_np: np.ndarray | None = None
    Rinv_np: np.ndarray | None = None
    tau_np: np.ndarray | None = None
    R_dev: jax.Array | None = None
    Rinv_dev: jax.Array | None = None
    tau_dev: jax.Array | None = None
    metric_np: np.ndarray | None = None
    active_filtered: bool = False

    def release(self) -> None:
        """Delete all owned device buffers cleanly (idempotent)."""
        seen: set[int] = set()
        for attr in (
            "positions", "rho_flat",
            "lloyd_positions", "lloyd_rho",
            "init_positions", "init_rho",
            "metric_tensor", "R_dev", "Rinv_dev", "tau_dev",
        ):
            arr = getattr(self, attr, None)
            if isinstance(arr, jax.Array) and id(arr) not in seen:
                seen.add(id(arr))
                if not arr.is_deleted():
                    arr.delete()


def prepare_kmeans_grid(
    avec,
    rho,
    *,
    mesh,
    mesh_axis: str | tuple[str, ...] = 'x',
    init_method: str = 'kpp',
    R=None,
    Rinv=None,
    tau=None,
    return_labels: bool = True,
    orbit_init: bool | None = None,
    min_active_points: int = 1,
) -> PreparedKMeansGrid:
    """Precompute and upload reusable device grid and symmetry state for k-means."""
    if init_method not in ('kpp', 'random'):
        raise ValueError(f"init_method must be 'kpp' or 'random', got {init_method!r}")
    orbit_aware = R is not None
    if orbit_aware and (Rinv is None or tau is None):
        raise ValueError("orbit mode requires all of (R, Rinv, tau)")

    avec_np = np.asarray(avec, dtype=np.float64)
    metric_np = avec_np @ avec_np.T
    offsets = static_offsets(build_min_image_offsets(metric_np))
    metric_tensor = dist.place(jnp.asarray(metric_np, dtype=jnp.float64), mesh)

    if orbit_aware:
        R_np = np.ascontiguousarray(R, dtype=np.int32)
        Rinv_np = np.ascontiguousarray(Rinv, dtype=np.int32)
        tau_np = np.ascontiguousarray(tau, dtype=np.float64)
        R_dev = dist.place(R_np, mesh)
        Rinv_dev = dist.place(Rinv_np, mesh)
        tau_dev = dist.place(tau_np, mesh)
        log.debug(f"PBC min-image offsets: {len(offsets)} (1 ⇒ orthorhombic); "
                  f"orbit mode: on (n_sym={int(R_np.shape[0])})")
    else:
        R_np = Rinv_np = tau_np = R_dev = Rinv_dev = tau_dev = None
        log.debug(f"PBC min-image offsets: {len(offsets)} (1 ⇒ orthorhombic); "
                  "orbit mode: off")

    shape = tuple(int(n) for n in rho.shape)
    min_active = max(1, int(min_active_points))
    can_filter_vacuum = (not return_labels) and (int(rho.size) > 65536)
    active_filtered = False
    # Orbit mode: reduce to one grid point per spatial orbit BEFORE k-means++
    # on production grids (>65,536 points, or when orbit_init=True) as well as
    # always in Lloyd.  Small regression grids (<=65,536 points, e.g. hsuite)
    # preserve exact full-grid PRNG draw ordering while Lloyd still uses the
    # orbit-reduced representatives.
    reduced = (grid_orbit_representatives(rho, Rinv_np, tau_np, R=R_np)
               if orbit_aware else None)
    if reduced is not None and can_filter_vacuum:
        pos_mask = np.isfinite(reduced[1]) & (reduced[1] > 0.0)
        n_pos = int(np.count_nonzero(pos_mask))
        if n_pos >= min_active and n_pos < reduced[0].size:
            reduced = (reduced[0][pos_mask], reduced[1][pos_mask])
            active_filtered = True

    active_non_orbit: tuple[np.ndarray, np.ndarray] | None = None
    if reduced is None and can_filter_vacuum:
        flat_rho = np.asarray(rho, dtype=np.float64).reshape(-1)
        pos_mask = np.isfinite(flat_rho) & (flat_rho > 0.0)
        n_pos = int(np.count_nonzero(pos_mask))
        if n_pos >= min_active and n_pos < flat_rho.size:
            active_idx = np.flatnonzero(pos_mask)
            active_non_orbit = (active_idx, flat_rho[active_idx])
            active_filtered = True

    use_orbit_init = (reduced is not None) and (
        True if init_method == 'random' else
        (bool(orbit_init) if orbit_init is not None else int(rho.size) > 65536)
    )
    need_full_grid = (
        return_labels
        or (active_non_orbit is None and (
            (not use_orbit_init)
            or (init_method == 'random' and not orbit_aware and int(rho.size) <= 65536)
        ))
    )
    if need_full_grid:
        positions, rho_flat, grid = dist.place_grid(rho, mesh, mesh_axis)
        n_grid_logical, n_grid_padded = grid.logical, grid.carrier
    else:
        positions = rho_flat = grid = None
        n_grid_logical = int(rho.size)
        n_grid_padded = n_grid_logical

    if reduced is not None:
        lloyd_positions, lloyd_rho, lloyd_grid = dist.place_points(
            reduced[0], reduced[1], shape, mesh, mesh_axis)
        log.debug(f"Orbit-reduced grid: {reduced[0].size} grid-orbit "
                  f"representatives of {n_grid_logical} points"
                  f"{' (vacuum filtered)' if active_filtered else ''}")
    elif active_non_orbit is not None:
        lloyd_positions, lloyd_rho, lloyd_grid = dist.place_points(
            active_non_orbit[0], active_non_orbit[1], shape, mesh, mesh_axis)
        log.debug(f"Vacuum-filtered active grid: {active_non_orbit[0].size} "
                  f"active points of {n_grid_logical}")
    else:
        lloyd_positions, lloyd_rho, lloyd_grid = positions, rho_flat, grid

    init_positions, init_rho, init_grid = (
        (lloyd_positions, lloyd_rho, lloyd_grid)
        if (use_orbit_init or active_non_orbit is not None)
        else (positions, rho_flat, grid)
    )
    return PreparedKMeansGrid(
        offsets=offsets,
        metric_tensor=metric_tensor,
        reduced=reduced,
        use_orbit_init=use_orbit_init,
        need_full_grid=need_full_grid,
        positions=positions,
        rho_flat=rho_flat,
        grid=grid,
        lloyd_positions=lloyd_positions,
        lloyd_rho=lloyd_rho,
        lloyd_grid=lloyd_grid,
        init_positions=init_positions,
        init_rho=init_rho,
        init_grid=init_grid,
        n_grid_logical=n_grid_logical,
        n_grid_padded=n_grid_padded,
        orbit_aware=orbit_aware,
        shape=shape,
        R_np=R_np,
        Rinv_np=Rinv_np,
        tau_np=tau_np,
        R_dev=R_dev,
        Rinv_dev=Rinv_dev,
        tau_dev=tau_dev,
        metric_np=metric_np,
        active_filtered=active_filtered,
    )


def weighted_kmeans_jax(
    avec,
    rho,
    N_c: int = 10,
    max_steps: int = 200,
    tolerance: float = 5e-3,
    seed: int = 0,
    *,
    mesh,
    mesh_axis: str | tuple[str, ...] = 'x',
    init_method: str = 'kpp',
    R=None,
    Rinv=None,
    tau=None,
    return_labels: bool = True,
    orbit_init: bool | None = None,
    prepared: PreparedKMeansGrid | None = None,
    fp32_dist: bool = False,
):
    """Density-weighted PBC k-means over the real-space FFT grid.

    Seed the centroids (k-means++ on ρ, or an i.i.d. ρ-weighted draw),
    then Lloyd-iterate to convergence: assign every grid point to its
    nearest centroid under the min-image lattice metric, move each
    centroid to the ρ-weighted mean of its cell, repeat.

    ``avec`` is the (3, 3) real-space lattice (rows are lattice vectors)
    and ``rho`` the (Nx, Ny, Nz) weight; both may be numpy.

    When ``(R, Rinv, tau)`` are supplied, runs the **orbit-aware** path:
    centroids become orbit *representatives* and each point's
    contribution is folded back to the rep frame through the minimising
    symmetry image, so the final set is closed under the point group.
    Pass the table from ``orbit_syms.real_space_action_tables(wfn, sym)``.

    When ``prepared`` (from :func:`prepare_kmeans_grid`) is supplied, its
    pre-placed device arrays are reused without uploading or deleting them
    (the caller is responsible for calling ``prepared.release()`` once done).

    Returns:
        labels  : cluster assignment for each grid point, or ``None`` when
            ``return_labels=False`` skips the final nearest-centroid pass.
            Its distributed extent is padded to the mesh divisor when
            necessary; entries
            beyond ``rho.size`` are the sentinel ``-1`` and are not logical
            grid points.
        centroids: (N_c, 3) fractional centroids / canonical reps in [0, 1).
        steps_taken: int.
        max_movement_sq: final max movement² in avec units squared.
    """
    if init_method not in ('kpp', 'random'):
        raise ValueError(f"init_method must be 'kpp' or 'random', got {init_method!r}")

    owns_prepared = prepared is None
    if owns_prepared:
        prepared = prepare_kmeans_grid(
            avec, rho, mesh=mesh, mesh_axis=mesh_axis,
            init_method=init_method, R=R, Rinv=Rinv, tau=tau,
            return_labels=return_labels, orbit_init=orbit_init,
            min_active_points=N_c,
        )

    temp_full_arrays: tuple[jax.Array, jax.Array] | None = None
    try:
        offsets = prepared.offsets
        metric_tensor = prepared.metric_tensor
        orbit_aware = prepared.orbit_aware
        reduced = prepared.reduced
        Nx, Ny, Nz = prepared.shape
        positions, rho_flat, grid = prepared.positions, prepared.rho_flat, prepared.grid
        lloyd_positions, lloyd_rho = prepared.lloyd_positions, prepared.lloyd_rho
        init_positions, init_rho, init_grid = (
            prepared.init_positions, prepared.init_rho, prepared.init_grid
        )
        n_grid_logical, n_grid_padded = (
            prepared.n_grid_logical, prepared.n_grid_padded
        )
        use_dist_random = (init_method == 'random') and (orbit_aware or n_grid_logical > 65536)
        use_reduced_init = (
            (init_grid is not None)
            and (N_c <= init_grid.logical)
            and (prepared.use_orbit_init or prepared.active_filtered)
        )
        use_orbit_random = (
            use_dist_random and use_reduced_init
            and ((orbit_aware and reduced is not None) or prepared.active_filtered)
        )
        need_full_now = (
            (init_method == 'random' and not use_orbit_random)
            or (init_method == 'kpp' and not use_reduced_init)
            or return_labels
        )
        if need_full_now and positions is None:
            positions, rho_flat, grid = dist.place_grid(rho, mesh, mesh_axis)
            n_grid_logical, n_grid_padded = grid.logical, grid.carrier
            temp_full_arrays = (positions, rho_flat)
            if init_method == 'kpp' and not use_reduced_init:
                init_positions, init_rho, init_grid = positions, rho_flat, grid

        log.debug(f"Grid: {Nx}×{Ny}×{Nz} = {n_grid_logical} points; N_c = {N_c}")

        with timing.section("init"):
            if init_method == 'kpp':
                centroids = kmeans_pp_init(
                    init_positions, init_rho, metric_tensor, N_c,
                    jax.random.PRNGKey(seed), offsets=offsets,
                    Rinv=prepared.Rinv_dev if orbit_aware else None,
                    tau=prepared.tau_dev if orbit_aware else None,
                    n_logical=init_grid.logical,
                    mesh=mesh, mesh_axis=mesh_axis,
                )
            elif use_dist_random:
                src_pos, src_rho, src_grid = (
                    (init_positions, init_rho, init_grid) if use_orbit_random
                    else (positions, rho_flat, grid)
                )
                centroids = dist.grid_weighted_random_points(
                    src_pos, src_rho, N_c, jax.random.PRNGKey(seed),
                    n_logical=src_grid.logical, mesh=mesh, grid_axis=mesh_axis,
                )
                if orbit_aware:
                    centroids = _sym.canonicalize_orbit(
                        centroids, prepared.Rinv_dev, prepared.tau_dev)
            else:
                idx = _weighted_random_indices(
                    rho_flat, jax.random.PRNGKey(seed), n_c=N_c)
                centroids = dist.grid_points(positions, idx, mesh, mesh_axis)
            centroids.block_until_ready()

        if (positions is not None) and n_grid_padded != n_grid_logical:
            log.debug(
                "K-means grid mesh padding: "
                f"{n_grid_logical} -> {n_grid_padded} points "
                f"(divisor {grid.divisor}); tail weights are zero"
            )
        centroids = dist.place(centroids, mesh)

        c_block_use = _pick_c_block(N_c, _FP32_C_BLOCK if fp32_dist else _DEFAULT_C_BLOCK)
        lloyd = make_lloyd_loop(
            mesh, N_c, max_steps, tolerance, offsets,
            R=prepared.R_np, Rinv=prepared.Rinv_np, tau=prepared.tau_np,
            R_dev=prepared.R_dev, Rinv_dev=prepared.Rinv_dev, tau_dev=prepared.tau_dev,
            metric_np=prepared.metric_np,
            c_block=c_block_use, mesh_axis=mesh_axis, fp32_dist=bool(fp32_dist),
        )
        with timing.section("lloyd"):
            centroids, steps, max_mv_sq = lloyd(
                lloyd_positions, centroids, lloyd_rho, metric_tensor,
            )
            centroids.block_until_ready()
        if owns_prepared and (reduced is not None or prepared.active_filtered):
            lloyd_positions.delete()
            lloyd_rho.delete()
        steps = int(steps)
        log.debug(f"Lloyd: {steps} steps, max movement = "
                  f"{float(jnp.sqrt(max_mv_sq)):.6f}")

        labels = None
        if return_labels:
            with timing.section("assign_labels"):
                if orbit_aware:
                    labels, _ = _assign_labels_orbit_nearest(
                        positions, centroids, metric_tensor, N_c,
                        c_block=_pick_c_block(N_c), offsets=offsets,
                        Rinv=prepared.Rinv_dev, tau=prepared.tau_dev,
                    )
                else:
                    labels = assign_labels_chunked(
                        positions, centroids, metric_tensor, N_c,
                        c_block=_pick_c_block(N_c), offsets=offsets,
                    )
                if n_grid_padded != n_grid_logical:
                    # Preserve the sharding-compatible padded shape, but make the
                    # non-grid tail impossible to mistake for a physical cluster
                    # assignment in any downstream inspection or pruning path.
                    labels = dist.mask_tail_sentinel(
                        labels, n_grid_logical, mesh, mesh_axis,
                    )
                labels.block_until_ready()

        max_mv_sq_host = float(max_mv_sq)
        return labels, centroids, steps, max_mv_sq_host
    finally:
        if temp_full_arrays is not None:
            for arr in temp_full_arrays:
                if not arr.is_deleted():
                    arr.delete()
        if owns_prepared:
            prepared.release()


# ─────────────────────────────────────────────────────────────────────────
# Host-side helpers for the CLI
# ─────────────────────────────────────────────────────────────────────────

def snap_centroids_to_grid(
    centroids_frac: np.ndarray,
    fft_grid: tuple[int, int, int],
    deduplicate: bool = True,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Round fractional centroids to the nearest FFT-grid integer indices.

    Returns ``(indices, fractional, n_duplicates_removed)``.
    """
    indices = np.round(centroids_frac * np.array(fft_grid)).astype(int) % fft_grid
    n_original = indices.shape[0]
    if deduplicate:
        indices = np.unique(indices, axis=0)
        n_duplicates = n_original - indices.shape[0]
        if n_duplicates > 0:
            log.debug(f"snap_centroids_to_grid: {n_duplicates} duplicates "
                      f"({n_original} → {indices.shape[0]} unique)")
    else:
        n_duplicates = 0
    return indices, indices.astype(float) / fft_grid, n_duplicates


def _highest_weight_free_points(
    weight, occupied, total, count, *, positive_only: bool = False,
):
    """Top free grid indices, ordered by weight then flat index.

    Partition one scalar-grid copy for the cutoff, then collect only the
    requested prefix in bounded blocks. Never sort or retain all free-grid
    indices. Occupied points sort after all finite weights; the block masks
    also exclude them when the input contains NaNs. When ``positive_only=True``
    and ``weight is not None``, non-positive and non-finite entries are excluded.
    """
    if weight is None or not positive_only:
        count = min(int(count), int(total) - len(occupied))
        if count == 0:
            return np.empty(0, dtype=np.int64)
        if weight is None:
            # At most len(occupied) entries of this prefix can be unavailable.
            return np.setdiff1d(np.arange(count + len(occupied)), occupied,
                                assume_unique=True)[:count]
        flat = np.asarray(weight, dtype=np.float64).reshape(-1)
        scores = -flat
        scores[occupied] = np.nan
        scores.partition(count - 1)
        cutoff = scores[count - 1]
        del scores
        invalid = None
    else:
        flat = np.asarray(weight, dtype=np.float64).reshape(-1)
        invalid = (~np.isfinite(flat)) | (flat <= 0.0)
        invalid[occupied] = True
        avail = int(total) - int(np.count_nonzero(invalid))
        count = min(int(count), avail)
        if count == 0:
            return np.empty(0, dtype=np.int64)
        scores = -flat
        scores[invalid] = np.nan
        scores.partition(count - 1)
        cutoff = scores[count - 1]
        del scores

    better_parts, tie_parts, n_ties = [], [], 0
    block = max(1 << 16, count)
    for start in range(0, total, block):
        stop = min(start + block, total)
        values = -flat[start:stop]
        if np.isnan(cutoff):
            better, tied = ~np.isnan(values), np.isnan(values)
        else:
            better, tied = values < cutoff, values == cutoff
        if invalid is not None:
            inv_blk = invalid[start:stop]
            better[inv_blk] = tied[inv_blk] = False
        else:
            lo, hi = np.searchsorted(occupied, (start, stop))
            local = occupied[lo:hi] - start
            better[local] = tied[local] = False
        better_parts.append(np.flatnonzero(better) + start)
        if n_ties < count:
            ties = np.flatnonzero(tied)[:count - n_ties] + start
            tie_parts.append(ties)
            n_ties += len(ties)
    better = np.concatenate(better_parts)
    ties = np.concatenate(tie_parts)[:count - len(better)]
    take = np.concatenate((better, ties))
    return take[np.lexsort((take, -flat[take]))]


def ensure_unique_centroids(
    centroids_frac: np.ndarray,
    fft_grid: tuple[int, int, int],
    rho: np.ndarray | None = None,
    *,
    positive_only: bool = False,
) -> np.ndarray:
    """Snap to the FFT grid; redistribute duplicates onto the highest-density
    unoccupied grid points (flat-index order for equal weights or no ρ).
    A scalar-grid partition finds the cutoff; only the requested replacement
    points are sorted, with bounded blocks used to resolve cutoff ties."""
    Nx, Ny, Nz = fft_grid
    indices = (np.round(centroids_frac * np.array(fft_grid)).astype(int)
               % np.array(fft_grid))
    # Encode (ix, iy, iz) → flat int for set arithmetic.
    lin = indices[:, 0] * (Ny * Nz) + indices[:, 1] * Nz + indices[:, 2]
    occupied, first_idx = np.unique(lin, return_index=True)
    n_dups = lin.shape[0] - occupied.shape[0]
    if n_dups == 0:
        return indices.astype(float) / fft_grid

    take = _highest_weight_free_points(
        rho, occupied, Nx * Ny * Nz, n_dups, positive_only=positive_only)
    if take.shape[0] < n_dups:
        log.warning(
            f"ensure_unique_centroids: only {take.shape[0]} unoccupied "
            f"grid points for {n_dups} duplicates; the rest are dropped.",
            extra=message(id="centroid_duplicates_dropped",
                          found=("unoccupied grid points",
                                 f"{take.shape[0]} for {n_dups} duplicates"),
                          needs="one distinct grid point per centroid",
                          fix="request fewer centroids or a finer FFT grid"))

    extra = np.stack([take // (Ny * Nz), (take // Nz) % Ny, take % Nz], axis=1)
    out = np.concatenate([indices[first_idx], extra], axis=0)
    return out.astype(float) / fft_grid


def _compute_grid_orbit_canonical(
    grid_tuple: tuple[int, int, int],
    rinv_arr: np.ndarray,
    tau_arr: np.ndarray,
    reciprocals: np.ndarray,
    *,
    validate: bool = True,
) -> np.ndarray:
    grid = np.asarray(grid_tuple, dtype=np.int64)
    canonical = np.arange(int(np.prod(grid)), dtype=np.int64)
    for reciprocal, shift in zip(reciprocals, tau_arr):
        row = _sym.fft_grid_pullback_perm(
            reciprocal[None], shift[None] * (2.0 * np.pi), grid,
            validate=bool(validate))[0]
        canonical = np.minimum(canonical, row)
    canonical.flags.writeable = False
    return canonical


_GRID_ORBIT_CANONICAL_CACHE: dict = {}


def grid_orbit_canonical(
    fft_grid, Rinv, tau, *, R=None, validate: bool = True,
) -> np.ndarray:
    """``(N_grid,)`` read-only flat index of each FFT-grid point's smallest-index
    orbit member under ``r' = Rinv·r + τ`` (every operation of the group).

    Streams one service-owned grid permutation at a time and caches the
    resulting read-only table (bounded LRU, maxsize=4) so
    ``symmetrize_on_grid``, Lloyd, and ``_restore_orbit_pool`` share a single
    full-grid scan.  When ``R`` (reciprocal-space rotations, ``inv(Rinv)``) is
    provided, avoids calling ``np.linalg.inv(Rinv)``.  Raises the service's
    ``RuntimeError`` when a translation is off the grid.
    """
    grid_tuple = tuple(int(v) for v in np.asarray(fft_grid, dtype=np.int64).reshape(3))
    rinv_arr = np.ascontiguousarray(Rinv, dtype=np.int64)
    tau_arr = np.ascontiguousarray(
        _sym.exact_translations(np.ascontiguousarray(tau, dtype=np.float64)),
        dtype=np.float64,
    )
    tau_arr = np.ascontiguousarray(np.where(tau_arr == 0.0, 0.0, tau_arr), dtype=np.float64)
    cache_key = (grid_tuple, rinv_arr.tobytes(), rinv_arr.shape,
                 tau_arr.tobytes(), tau_arr.shape)
    hit = _GRID_ORBIT_CANONICAL_CACHE.get(cache_key)
    if hit is not None:
        # Refresh LRU order.
        _GRID_ORBIT_CANONICAL_CACHE[cache_key] = _GRID_ORBIT_CANONICAL_CACHE.pop(cache_key)
        return hit

    reciprocals = None
    if R is not None:
        r_arr = np.ascontiguousarray(R, dtype=np.int64)
        eye3 = np.eye(3, dtype=np.int64)
        if (r_arr.shape == rinv_arr.shape and np.all(
                np.einsum('sij,sjk->sik', r_arr, rinv_arr) == eye3[None, :, :])):
            reciprocals = r_arr
    if reciprocals is None:
        reciprocals = np.rint(
            np.linalg.inv(rinv_arr.astype(np.float64))).astype(np.int64)

    canonical = _compute_grid_orbit_canonical(
        grid_tuple, rinv_arr, tau_arr, reciprocals, validate=bool(validate),
    )
    _GRID_ORBIT_CANONICAL_CACHE[cache_key] = canonical
    while len(_GRID_ORBIT_CANONICAL_CACHE) > 4:
        _GRID_ORBIT_CANONICAL_CACHE.pop(next(iter(_GRID_ORBIT_CANONICAL_CACHE)))
    return canonical


def grid_orbit_representatives(weight, Rinv, tau, *, R=None):
    """One grid point per spatial orbit and the orbit's summed weight.

    Returns ``(flat_index, orbit_weight)``, or ``None`` when an operation's
    translation is off the grid (the Lloyd step then keeps every point).
    Summing is exact for any weight: a point's orbit distance and its
    folded rep-frame displacement are the same for every orbit member.
    """
    weight = np.asarray(weight, dtype=np.float64)
    try:
        canonical = grid_orbit_canonical(weight.shape, Rinv, tau, R=R)
    except RuntimeError as exc:
        log.debug(f"Lloyd keeps every grid point: {exc}")
        return None
    flat_index = np.flatnonzero(canonical == np.arange(canonical.size))
    summed = np.bincount(canonical, weights=weight.reshape(-1),
                         minlength=canonical.size)
    return flat_index, summed[flat_index]


def _restore_orbit_pool(
    indices, fft_grid, weight, Rinv, tau, target, *, positive_only: bool = True,
):
    """Restore snapped duplicate points with complete, unoccupied orbits.

    As on the literal-point route, prefer the highest-weight free grid
    points, with flat grid index breaking ties. The input weight has already
    been symmetrized: all members of a spatial orbit carry the same Lloyd
    mass. Stream one service-owned grid permutation or added orbit at a time;
    the working set is
    O(N_grid + N_candidates), never grid by candidate or grid by symmetry.
    """
    grid = np.asarray(fft_grid, dtype=np.int64)
    total = int(np.prod(grid))
    target = min(int(target), total)
    if len(indices) >= target:
        return indices
    occupied = np.zeros(total, dtype=bool)
    occupied[np.ravel_multi_index(np.asarray(indices).T, tuple(grid))] = True
    weights = np.asarray(weight, dtype=np.float64).reshape(-1)
    # Stream permutations to identify free whole orbits. Checking a small
    # final budget remainder must not Fourier-transform every free point or
    # construct every free orbit individually on a million-point grid.
    canonical = grid_orbit_canonical(grid, Rinv, tau)
    sizes = np.bincount(canonical, minlength=total)
    present = np.bincount(canonical[occupied], minlength=total)
    if np.any((present > 0) & (present != sizes)):
        raise RuntimeError("snapped centroid pool is not closed under its spatial orbits")
    orbit_weight = np.bincount(
        canonical, weights=np.maximum(weights, 0.0), minlength=total)
    free_mask = (sizes > 0) & (present == 0)
    if positive_only and bool(np.any(orbit_weight > 0.0)):
        free_mask &= (orbit_weight > 0.0)
    free = np.flatnonzero(free_mask)
    # Flat grid index makes equal-weight choices deterministic.
    free = free[np.lexsort((free, -weights[free]))]
    parts = [np.asarray(indices, dtype=np.int64)]
    count = len(indices)
    for point in free:
        if count + sizes[point] > target:
            continue
        seed = np.column_stack(np.unravel_index([point], tuple(grid)))
        orbit = np.sort(np.ravel_multi_index(_sym.unfold_orbits_on_lattice(
            seed, grid, Rinv, tau)[0].T, tuple(grid)))
        parts.append(np.column_stack(np.unravel_index(orbit, tuple(grid))))
        count += len(orbit)
        if count == target:
            break
    return np.concatenate(parts, axis=0)


# ─────────────────────────────────────────────────────────────────────────
# Init-method heuristics (host-side)
# ─────────────────────────────────────────────────────────────────────────
#
# When N_c is a sizeable fraction of the FFT grid, kmeans++ init costs
# O(N_c · P). The density-weighted random fallback avoids that seeding cost;
# it can reach a different Lloyd local minimum.

_KPP_SKIP_FRACTION = 0.10
_KPP_MAX_CENTROIDS = 8192
_DENSE_WARN_FRACTION = 0.25


def _decide_init_method(n_c: int, n_rtot: int,
                        threshold: float = _KPP_SKIP_FRACTION,
                        max_kpp_centroids: int = _KPP_MAX_CENTROIDS,
                        ) -> tuple[str, str | None]:
    if n_c > int(max_kpp_centroids):
        return ('random',
                f"n_centroids = {n_c} > {int(max_kpp_centroids)} = "
                f"max_kpp_centroids; using density-weighted random init "
                f"to avoid {n_c} sequential multi-rank k-means++ steps.")
    if n_c > int(n_rtot * threshold):
        return ('random',
                f"n_centroids = {n_c} > {int(n_rtot * threshold)} = "
                f"n_rtot · {threshold:g}; using density-weighted random init.")
    return 'kpp', None


def _warn_dense_grid_regime(m_cand: int, n_c: int, n_rtot: int,
                            threshold: float = _DENSE_WARN_FRACTION,
                            ) -> str | None:
    if n_c > int(n_rtot * threshold):
        return (f"WARNING: n_centroids = {n_c} > {int(n_rtot * threshold)} = "
                f"n_rtot · {threshold:g}; the requested selection is dense "
                f"on the FFT grid, so check candidate coverage and Gram "
                f"conditioning. Proceeding with k-means + prune.")
    return None
