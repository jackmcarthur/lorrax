"""Mini-BZ Voronoi sampling, cell averaging, and the 3D body-head table.

Three things live here, and they are three because BerkeleyGW's
``Common/minibzaverage.f90`` treats them as three:

1. **The draw** — :func:`wrap_points_to_voronoi` and
   :func:`minibz_voronoi_batches`: uniform (or scrambled-Sobol) points on
   the Voronoi cell of the mini-BZ, mapped to Cartesian δq offsets.
2. **The kernel** — :func:`_minibz_kernel_bare`: the bare Coulomb value at
   ``shift + δq``, four truncation flavours.
3. **The average** — :func:`minibz_average`: the two BGW branches
   (Baldereschi-Tosatti analytic sphere at ``|shift|→0``, adaptive MC
   otherwise), and :func:`build_v_head_miniBZ_fn_3d`, the 3D body head
   the G-flat V_q path injects at the ``argmin |q+G|`` slots.

THE BODY HEAD IS A FUNCTION OF K, NOT A TABLE INDEXED BY q.  Before
2026-08-08 this module built an ``(nkx, nky, nkz)`` array
(``build_v_head_miniBZ_avg_3d``) and the driver dropped it at the slot
labelled Miller-(0,0,0).  That label is not equivariant under q → −q and
cost V_q 6.0e−3 of reciprocity; the fix injects at ``argmin |q+G|²``
instead, every tied slot valued from its OWN Cartesian K, so a per-q
scalar can no longer carry the answer.  See
:func:`~vcoul.base.v_qG_table`'s HEAD SLOT note for the whole argument
and its measurements.

THE ROW CONVENTION IS THE WHOLE BALLGAME.  ``bvec`` rows are the
Cartesian reciprocal vectors, so a fractional draw ``U`` maps to
Cartesian by ``U @ bvec``.  Since the 2026-08-07 consolidation that map
exists ONCE, as :func:`minibz_frac_to_cart`, and every draw in this
module routes through it (the mini-BZ affine likewise through
:func:`minibz_cell_affine`); see the docstring of
:func:`build_miniBZ_dq_cart` for what the transposed spelling cost
and why silicon cannot see it.

WHAT THE CONSOLIDATION DID AND DID NOT UNIFY.  The 3D body head
(:func:`build_v_head_miniBZ_fn_3d`) and the q→0 head
(:func:`minibz_voronoi_batches` + :func:`minibz_average`) were born as
independent implementations that diverged nine ways (survey
w1_vcoul.md §1.3).  Consolidated here — single-sourced, geometry only:
the frac→Cartesian draw map, the mini-BZ affine, and the bare-3D kernel
(the body head now evaluates through :func:`_minibz_kernel_bare`).
DELIBERATELY KEPT DIVERGENT, because each would move the frozen
``si_bse_debug`` reference beyond the 358bb0b fix and the phase allows
exactly one physics-moving commit (all four are REGISTERED owner
questions riding the same refreeze):

  =============  =========================  ==========================
  axis           body head (this file)      q→0 head (this file)
  =============  =========================  ==========================
  generator      RandomState(seed=42),      scrambled Sobol, seed=rep
                 centrosymmetrised
  estimator      plain mean over all 2·nmc  BGW adaptive N_Q + analytic
                                            sphere branch, qmc_reps=10
  Voronoi fold   nmax=1 (hard)              nmax 1 or 3 (BGW ncell=3)
  volume         × 1/celvol at return       bare; caller divides
  =============  =========================  ==========================

The body head's ``{δq} = {−δq}`` closure (2026-08-08) is NOT one of the
divergences: it is a correctness requirement of the argmin injection —
see :func:`build_miniBZ_dq_cart`.

THE FOURTH COPY OF THE DRAW GEOMETRY IS GONE (verified 2026-08-22).
``bse.vq_interp``'s rank-parallel ``fold_in`` draw used to spell the
frac→Cartesian map, the Voronoi wrap and the mini-BZ affine locally; it
now calls :func:`minibz_frac_to_cart`, :func:`wrap_points_to_voronoi` and
:func:`minibz_cell_affine` through the public API (``vq_interp.py`` ~:1738).
Its own comment records the measurement that licensed the swap —
bit-identical to the local spellings over 200 random cells, both helpers
exactly equal in float64 — so the BSE fixtures did not move.  What is
still ITS own is the PRNG (``jax.random.fold_in``, rank-parallel by
construction) and the ``nmax=3`` choice, and both are deliberate.  *(This
paragraph previously said the rewiring was registered rather than done.)*

SCIPY IS QUARANTINED HERE.  It is the service's one optional dependency,
and the only thing it provides is the scrambled-Sobol generator.  See
:func:`minibz_voronoi_batches` for the announce-or-refuse gate.
"""
from __future__ import annotations

import collections
from dataclasses import InitVar, dataclass, field
import functools
import hashlib
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from vcoul.quadrature import gauss_legendre_interval

__all__ = [
    "COULOMB_GAUGE_TT_SIGN",
    "apply_transverse_projector",
    "transverse_projector",
    "wrap_points_to_voronoi",
    "minibz_frac_to_cart",
    "minibz_cell_affine",
    "minibz_voronoi_batches",
    "sample_minibz_qpoints",
    "minibz_inscribed_sphere_r2",
    "minibz_average",
    "minibz_moment_tensor",
    "minibz_transverse_head_avg",
    "SlabMinibzPhotonReceipt",
    "slab_minibz_photon_cubature",
    "slab_minibz_graded_photon_cubature",
    "validate_slab_minibz_photon_receipt",
    "iter_minibz_photon_samples",
    "bulk_photon_D_raw",
    "build_miniBZ_dq_cart",
    "build_v_head_miniBZ_fn_3d",
]


#: Lorentz-metric sign of the spatial Coulomb-gauge photon block in the
#: stored ``(C, Tx, Ty, Tz)`` current basis.  The geometric transverse
#: projector remains ``P_T = I - Khat Khat``; physical bare interactions use
#: ``D_TT = COULOMB_GAUGE_TT_SIGN * v * P_T``.  This is the single sign owner
#: shared by the G-flat TT builder and streamed mini-BZ photon samples.
COULOMB_GAUGE_TT_SIGN = -1.0


#: One rule for bare and screened integrands: the same Γ-to-edge Duffy
#: triangles, with the radial axis cut into the geometric panels
#: ``[0, 4^-6], [4^-6, 4^-5], ..., [1/4, 1]``.  A ladder order is the
#: Gauss--Legendre count per radial panel; each edge carries 32 points.  A
#: screened slab integrand has a near-Γ scale set by the response (the TT
#: block's 2D magnetostatic screening, ``q* ~ 8 pi z_c |Pi_TT - C|``) that the
#: single-panel rule resolves only algebraically (3 % at order 32 on CrI3
#: 3x3); the panels resolve it geometrically (1e-10).
_SLAB_MINIBZ_GRADED_METHOD = (
    "true_ws_polygon_duffy_graded_gauss_legendre_v1")
_SLAB_MINIBZ_GRADED_ORDERS = (16, 24, 32)
_SLAB_MINIBZ_GRADED_PANELS = (0.0,) + tuple(4.0 ** -k for k in range(6, -1, -1))
_SLAB_MINIBZ_GRADED_ANGULAR = 32
_SLAB_MINIBZ_RECEIPT_TOKEN = object()


class _SlabMinibzPhotonChunk(NamedTuple):
    """One weighted, fixed-shape rule issued with a slab receipt."""

    order: int
    q_cart: np.ndarray
    D_raw: np.ndarray
    physical_count: int
    sample_weight: np.ndarray


@dataclass(frozen=True)
class SlabMinibzPhotonReceipt:
    """Provider-issued exact slab mini-BZ cubature and its geometry facts.

    This is the one deliberately typed service result: the screened Dyson
    consumer must be able to distinguish an exact Wigner--Seitz/Duffy ladder
    from the legacy Sobol iterator without trusting caller-supplied labels.
    The private token prevents accidental construction outside the provider;
    all geometry and rule diagnostics travel with the immutable receipt.
    """

    method: str
    orders: tuple[int, int, int]
    reciprocal_lattice_rows: tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ]
    kgrid: tuple[int, int, int]
    mini_lattice_rows: tuple[tuple[float, float], tuple[float, float]]
    polygon_vertices: tuple[tuple[float, float], ...]
    polygon_area: float
    slab_zc: float
    cell_volume: float
    physical_counts: tuple[int, int, int]
    padded_counts: tuple[int, int, int]
    weight_sum_defects: tuple[float, float, float]
    weighted_q_centroids: tuple[tuple[float, float, float], ...]
    chunks: tuple[_SlabMinibzPhotonChunk, ...] = field(
        repr=False, compare=False)
    _issue_token: InitVar[object] = None
    # ``init=False`` is load-bearing: dataclasses.replace() does not copy the
    # stored issuance token or digest, and its default ``_issue_token=None``
    # is refused by __post_init__.  The ndarray write flags below are only
    # accidental-mutation friction; validation rechecks the stored token, a
    # digest, and every regenerated payload before production consumption.
    _provider_token: object = field(
        init=False, default=None, repr=False, compare=False)
    _provider_digest: str = field(
        init=False, default="", repr=False, compare=False)

    def __post_init__(self, _issue_token) -> None:
        if _issue_token is not _SLAB_MINIBZ_RECEIPT_TOKEN:
            raise TypeError(
                "SlabMinibzPhotonReceipt is issued only by "
                "slab_minibz_photon_cubature")
        object.__setattr__(self, "_provider_token", _issue_token)


def minibz_frac_to_cart(U, bvec):
    """Fractional draw → Cartesian: ``U @ bvec``, and ONLY that spelling.

    ``bvec`` rows are the Cartesian reciprocal vectors, so the row-space
    product maps the unit cube onto the b1,b2,b3 parallelepiped — a
    fundamental domain of the reciprocal lattice, which
    :func:`wrap_points_to_voronoi` then maps measure-preservingly onto
    the Voronoi cell.  The transposed spelling (``U @ bvec.T``) is NOT a
    fundamental domain of that lattice and shipped as a three-month bias
    in the 3D body head (fixed 358bb0b).  Every draw in this module
    routes through this function so the convention is decidable in
    exactly one place; it is polymorphic over numpy/jax — the caller's
    array module performs the matmul, so a numpy caller's bits do not
    change because a jax caller exists.
    """
    return U @ bvec


def minibz_cell_affine(bvec, kgrid):
    """The mini-BZ affine: full-cell Voronoi points → mini-BZ δq offsets.

    ``bvec.T @ diag(1/kgrid) @ inv(bvec.T)`` — scales fractional
    coordinates by ``1/kgrid`` while staying in Cartesian, so a point
    wrapped to the FULL reciprocal Voronoi cell becomes an offset in the
    mini-BZ Voronoi cell.  numpy float64 (single implementation); jax
    callers ``jnp.asarray`` the (3,3) result.
    """
    bvec = np.asarray(bvec, dtype=np.float64)
    kg = np.asarray([int(s) for s in np.ravel(kgrid)], dtype=np.float64)
    return bvec.T @ (np.diag(1.0 / kg) @ np.linalg.inv(bvec.T))

#: nsamples the uniform fallback is raised to when Sobol demotes.  BGW's
#: plain-MC arm needs many more points than a scrambled Sobol sequence for
#: the same head accuracy; this bump was in the code before the extraction
#: and was applied SILENTLY, which is exactly what the announcement below
#: exists to end.
_UNIFORM_FALLBACK_NSAMPLES = 2_500_000


@functools.lru_cache(maxsize=16)
def _unit_box_voronoi_table(bvec_bytes: bytes, nmax: int):
    """Exact 8-vertex domination-pruned shifts & inscribed sphere for ``[0, 1]^3 @ bvec``.

    For any ``x = u @ bvec`` with ``u in [0, 1]^3``, ``||x - h||^2 - ||x - g||^2``
    is affine in ``x``, so its maximum over the unit parallelepiped is attained at
    one of its 8 vertices ``{0, 1}^3 @ bvec``.  Any shift ``g`` in ``{-nmax..nmax}^3``
    strictly beaten by another shift ``h`` at all 8 vertices can never be the argmin
    for any point in ``[0, 1]^3 @ bvec`` and is pruned exactly (e.g. 343 -> 14 on Si
    fcc, 343 -> 16 on MoS2 hex, 343 -> 24 on skewed triclinic at ``nmax=3``).

    Additionally computes the exact inscribed-sphere squared radius ``r2_ins`` over
    all nonzero lattice differences ``g - c`` with ``g in {-nmax..nmax}^3`` and
    ``c in {0, 1}^3``.  Any centered point ``x0 = (u - rint(u)) @ bvec`` with
    ``||x0||^2 < r2_ins`` is provably at its unique nearest shift already.
    """
    bvec = np.frombuffer(bvec_bytes, dtype=np.float64).reshape(3, 3)
    nm = int(nmax)
    if nm <= 0:
        z = np.zeros((1, 3), dtype=np.float64)
        return z, np.zeros((1,), dtype=np.float64), np.inf
    g = np.arange(-nm, nm + 1, dtype=np.int64)
    shifts_int = np.stack(
        np.meshgrid(g, g, g, indexing="ij"), axis=-1).reshape(-1, 3)
    cand = shifts_int @ bvec  # (M, 3)

    # All differences g - c for g in {-nm..nm}^3, c in {0,1}^3 lie in {-(nm+1)..nm}^3.
    gd = np.arange(-(nm + 1), nm + 1, dtype=np.int64)
    d_int = np.stack(
        np.meshgrid(gd, gd, gd, indexing="ij"), axis=-1).reshape(-1, 3)
    d_int = d_int[np.any(d_int != 0, axis=1)]
    d_cart = d_int @ bvec
    r2_ins = 0.25 * float(np.min(np.einsum("ij,ij->i", d_cart, d_cart)))

    c_int = np.stack(
        np.meshgrid([0, 1], [0, 1], [0, 1], indexing="ij"), axis=-1).reshape(-1, 3)
    corners = c_int @ bvec  # (8, 3)
    diff = corners[:, None, :] - cand[None, :, :]
    d2 = np.sum(diff * diff, axis=2)  # (8, M)
    tol = 1.0e-10 * max(float(np.max(d2)), 1.0)
    order = np.argsort(np.mean(d2, axis=0))
    cand_ord = cand[order]
    d2_ord = d2[:, order]
    keep_idx: list[int] = []
    for i in range(len(order)):
        di = d2_ord[:, i]
        dominated = False
        for j in keep_idx:
            if np.all(d2_ord[:, j] + tol < di):
                dominated = True
                break
        if not dominated:
            keep_idx.append(i)
    pruned = np.ascontiguousarray(cand_ord[keep_idx], dtype=np.float64)
    c2 = np.ascontiguousarray(
        0.5 * np.einsum("ij,ij->i", pruned, pruned), dtype=np.float64)
    return pruned, c2, r2_ins


def _wrap_unit_box_to_minibz_np(
    unit_draw,
    bvec_np: np.ndarray,
    randlims_np: np.ndarray,
    *,
    nmax: int,
    is_2d: bool = False,
) -> np.ndarray:
    """Fold ``unit_draw in [0, 1)^3`` to Cartesian mini-BZ offsets in L2-resident host NumPy."""
    bvec = np.ascontiguousarray(bvec_np, dtype=np.float64)
    cand, c2, r2_ins = _unit_box_voronoi_table(bvec.tobytes(), int(nmax))
    cT = np.ascontiguousarray(cand.T, dtype=np.float64)
    rT = np.ascontiguousarray(randlims_np.T, dtype=np.float64)
    u = np.asarray(unit_draw, dtype=np.float64)
    n = int(u.shape[0])
    out = np.empty((n, 3), dtype=np.float64)
    r2_safe = (1.0 - 1.0e-12) * r2_ins
    blk = 32768
    for s in range(0, n, blk):
        e = min(s + blk, n)
        u_blk = u[s:e]
        x0 = (u_blk - np.rint(u_blk)) @ bvec
        d2_0 = np.einsum("ij,ij->i", x0, x0)
        need = np.flatnonzero(d2_0 >= r2_safe)
        if need.size:
            rc = u_blk[need] @ bvec
            scores = c2[None, :] - rc @ cT
            best = np.argmin(scores, axis=1)
            x0[need] = rc - cand[best]
        out[s:e] = x0 @ rT
    if is_2d:
        out[:, 2] = 0.0
    return out


@functools.partial(jax.jit, static_argnames=('nmax',))
def wrap_points_to_voronoi(randcart, bvec, nmax: int = 1):
    """Wrap Cartesian points onto the Voronoi cell of the ``bvec`` lattice.

    Helper function to get test q-points for mini-BZ average with correct
    Voronoi cell.  Uses ``argmin_m (0.5*|c_m|^2 - x.c_m)`` (avoiding the
    ``(N, M, 3)`` broadcast tensor and ``sqrt``), and tiles over shifts when
    ``M > 64`` (e.g. ``nmax=3``, ``M=343``) so peak memory stays O(N * 32)
    instead of O(N * M * 3).

    ``nmax`` is the replica half-width: the candidate shifts are
    ``{-nmax..nmax}^3 @ bvec``.  1 is the historical value (and is what
    the q=0 head is pinned to); 3 is BGW's ``ncell``, which a skewed cell
    needs because the nearest lattice point can be two replicas away.
    """
    randcart_j = jnp.asarray(randcart, dtype=jnp.float64)
    bvec_j = jnp.asarray(bvec, dtype=jnp.float64)

    grid = jnp.arange(-nmax, nmax + 1)
    shifts = jnp.stack(jnp.meshgrid(grid, grid, grid, indexing="ij"),
                       axis=-1).reshape(-1, 3)
    candidate_shifts = shifts @ bvec_j  # (M, 3)
    c2 = 0.5 * jnp.sum(candidate_shifts * candidate_shifts, axis=1)  # (M,)
    n_shifts = int(candidate_shifts.shape[0])

    if n_shifts <= 64:
        scores = c2[None, :] - (randcart_j @ candidate_shifts.T)  # (N, M)
        best_idx = jnp.argmin(scores, axis=1)
        return randcart_j - candidate_shifts[best_idx]

    tile = 32
    n_tiles = (n_shifts + tile - 1) // tile
    pad = n_tiles * tile - n_shifts
    if pad > 0:
        cand_pad = jnp.concatenate(
            [candidate_shifts, jnp.zeros((pad, 3), dtype=jnp.float64)], axis=0)
        c2_pad = jnp.concatenate(
            [c2, jnp.full((pad,), jnp.inf, dtype=jnp.float64)], axis=0)
    else:
        cand_pad = candidate_shifts
        c2_pad = c2

    n_pts = int(randcart_j.shape[0])
    init_score = jnp.full((n_pts,), jnp.inf, dtype=jnp.float64)
    init_idx = jnp.zeros((n_pts,), dtype=jnp.int32)

    def _tile_step(t, carry):
        best_score, best_idx = carry
        start = t * tile
        c_blk = jax.lax.dynamic_slice(cand_pad, (start, 0), (tile, 3))
        c2_blk = jax.lax.dynamic_slice(c2_pad, (start,), (tile,))
        sc_blk = c2_blk[None, :] - (randcart_j @ c_blk.T)
        loc_idx = jnp.argmin(sc_blk, axis=1)
        loc_min = jnp.take_along_axis(sc_blk, loc_idx[:, None], axis=1)[:, 0]
        better = loc_min < best_score
        best_score = jnp.where(better, loc_min, best_score)
        best_idx = jnp.where(better, (start + loc_idx).astype(jnp.int32), best_idx)
        return best_score, best_idx

    _, best_idx = jax.lax.fori_loop(0, n_tiles, _tile_step, (init_score, init_idx))
    return randcart_j - candidate_shifts[best_idx]


def _build_sobol_3d_dirnums() -> np.ndarray:
    """Exact 32-bit 3D Joe-Kuo Sobol direction numbers (matches ``scipy.stats.qmc.Sobol(d=3, bits=32)``)."""
    bits = 32
    v = np.zeros((bits, 3), dtype=np.uint32)
    # Dim 0: van der Corput base 2
    for j in range(bits):
        v[j, 0] = np.uint32(1) << np.uint32(bits - 1 - j)
    # Dim 1: s=1, a=0, m=[1] -> m_k = (2 * m_{k-1}) ^ m_{k-1}
    m1 = [0] * (bits + 1)
    m1[1] = 1
    for k in range(2, bits + 1):
        m1[k] = (2 * m1[k - 1]) ^ m1[k - 1]
    for j in range(bits):
        v[j, 1] = np.uint32(m1[j + 1]) << np.uint32(bits - 1 - j)
    # Dim 2: s=2, a=1 (x^2 + x + 1), m=[1, 3] -> m_k = (2*m_{k-1}) ^ (4*m_{k-2}) ^ m_{k-2}
    m2 = [0] * (bits + 1)
    m2[1], m2[2] = 1, 3
    for k in range(3, bits + 1):
        m2[k] = (2 * m2[k - 1]) ^ (4 * m2[k - 2]) ^ m2[k - 2]
    for j in range(bits):
        v[j, 2] = np.uint32(m2[j + 1]) << np.uint32(bits - 1 - j)
    return v


_SOBOL_3D_DIRNUMS = _build_sobol_3d_dirnums()


def _sobol_3d_base2(m: int, *, scramble: bool = True, seed: int = 0) -> np.ndarray:
    """Draw ``2**m`` 3D Sobol points in ``[0, 1)^3`` in pure NumPy (zero SciPy).

    Uses 32-bit Joe-Kuo direction numbers in reflected Gray-code order
    (bit-identical to ``scipy.stats.qmc.Sobol(d=3, scramble=False, bits=32)``)
    with Matousek linear-matrix scrambling (LMS) + digital shift seeded
    deterministically via ``np.random.default_rng(seed)`` when ``scramble=True``.
    """
    m_int = int(m)
    if m_int < 0 or m_int > 32:
        raise ValueError(f"_sobol_3d_base2: m={m_int} outside [0, 32]")
    bits = 32
    if scramble:
        rng = np.random.default_rng(int(seed))
        v_eff = np.zeros((m_int, 3), dtype=np.uint32)
        for d in range(3):
            # Lower-triangular GF(2) scramble matrix L_d with 1s on diagonal:
            # column c has bit (bits-1-c) = 1 and uniform random bits below it.
            l_cols = np.empty(bits, dtype=np.uint32)
            for c in range(bits):
                lo_bits = bits - 1 - c
                rand_below = (
                    int(rng.integers(0, 1 << lo_bits, dtype=np.uint64))
                    if lo_bits > 0 else 0
                )
                l_cols[c] = np.uint32((1 << lo_bits) | rand_below)
            for j in range(m_int):
                word = int(_SOBOL_3D_DIRNUMS[j, d])
                acc = np.uint32(0)
                for c in range(bits):
                    if (word >> (bits - 1 - c)) & 1:
                        acc ^= l_cols[c]
                v_eff[j, d] = acc
        shift = rng.integers(0, 1 << bits, size=(3,), dtype=np.uint64).astype(np.uint32)
    else:
        v_eff = _SOBOL_3D_DIRNUMS[:m_int]
        shift = np.zeros((3,), dtype=np.uint32)

    pts = np.empty((1 << m_int, 3), dtype=np.uint32)
    pts[0] = shift
    for bit in range(m_int):
        step = 1 << bit
        pts[step : step * 2] = pts[step - 1 :: -1] ^ v_eff[bit]
    return pts.astype(np.float64) * np.ldexp(1.0, -bits)


def _iter_minibz_voronoi_batches(
    bvec, kgrid, *,
    nsamples: int = 2**18,
    method: str = "sobol",
    qmc_reps: int = 10,
    nmax: int = 1,
    is_2d: bool = False,
    seed_offset: int = 0,
):
    """Yield mini-BZ Voronoi draws one replicate at a time.

    This is the sole implementation of the draw.  The public list-returning
    :func:`minibz_voronoi_batches` and the streamed photon-kernel provider both
    consume it, so streaming cannot acquire a second seed, geometry, or
    Sobol-demotion policy.

    See :func:`minibz_voronoi_batches` for the public contract.
    """
    bvec_np = np.ascontiguousarray(bvec, dtype=np.float64)
    nkx, nky, nkz = (int(s) for s in kgrid)
    b_mini = bvec_np / np.asarray([nkx, nky, nkz], dtype=np.float64)[:, None]
    if is_2d:
        try:
            u2, v2 = _gauss_reduce_2d_lattice(b_mini[0, :2], b_mini[1, :2])
            b_wrap = b_mini.copy()
            b_wrap[0, :2] = u2
            b_wrap[1, :2] = v2
        except ValueError:
            b_wrap = b_mini
    else:
        b_wrap = _lll_reduce_3d(b_mini)
    eye3 = np.eye(3, dtype=np.float64)

    def _map_unit_draw(unit_draw):
        return _wrap_unit_box_to_minibz_np(
            unit_draw, b_wrap, eye3, nmax=nmax, is_2d=is_2d)

    want = str(method).lower()
    if want in ("sobol", "auto"):
        import math as _math
        m = max(1, int(_math.floor(_math.log2(max(2, int(nsamples))))))
        for rep in range(max(1, int(qmc_reps))):
            yield _map_unit_draw(
                _sobol_3d_base2(m, scramble=True, seed=rep + int(seed_offset))
            )
        return

    # Explicit uniform path (method="uniform" or unrecognized token).
    key = jax.random.PRNGKey(int(seed_offset))
    randvals = np.asarray(
        jax.random.uniform(key, (nsamples, 3), dtype=jnp.float64),
        dtype=np.float64,
    )
    yield _map_unit_draw(randvals)


#: Mapped mini-BZ draws, keyed by everything the draw depends on (cell, q
#: grid, count, sequence, replicates, fold, dimension, seed).  The draw is
#: deterministic, so a hit returns the arrays a redraw would make, bit for
#: bit.  The q=0 head asks for the same draw at every head sample of every
#: map.  Bounded host NumPy arrays (zero GPU HBM).
_DRAW_CACHE: "collections.OrderedDict" = collections.OrderedDict()
_DRAW_CACHE_ENTRIES = 4


def minibz_voronoi_batches(
    bvec, kgrid, *,
    nsamples: int = 2**18,
    method: str = "sobol",
    qmc_reps: int = 10,
    nmax: int = 1,
    is_2d: bool = False,
    seed_offset: int = 0,
):
    """Core mini-BZ Voronoi sampler on RAW arrays (no wfn/meta wrapper).

    ``bvec`` — (3,3) Cartesian reciprocal vectors (rows, 1/bohr, incl. blat).
    ``kgrid`` — (nkx, nky, nkz) q-grid.  Returns a list of ``(N, 3)``
    Cartesian mini-BZ offset batches (δq), one per Sobol replicate (or a
    single uniform-fallback batch).  ``nmax`` is the Voronoi-fold replica
    half-width (BGW ``ncell=3``; default 1 preserves the historical q=0
    head).  ``is_2d`` zeros the qz component.  ``seed_offset`` shifts the
    Sobol scramble seed so an independent draw can be requested for a
    seed-stability check.

    Single source for both :func:`sample_minibz_qpoints` (geometry wrapper,
    GW head) and the BSE per-Q head (``bse.vq_interp.minibz_head_vlr``).

    THE SCIPY GATE (``method``), announce-or-refuse:

    ``"sobol"``
        Scrambled Sobol, ``qmc_reps`` replicates, seed ``rep +
        seed_offset``.  This is the production default and the pinned
        reference path.  If ``scipy.stats.qmc`` cannot be had, this
        **REFUSES** — an explicit request never silently becomes a
        different generator.
    ``"auto"``
        Sobol if it can, otherwise the uniform fallback, ANNOUNCED once
        (including the ``nsamples`` bump, which was silent before the
        extraction).  This is what a caller that does not care should say.
    ``"uniform"``
        The ``jax.random`` fallback on purpose, with NO nsamples bump and
        no announcement.  Any other token means the same thing — that is
        the pre-extraction behaviour (``use_qmc = method.lower() ==
        "sobol"``) and it is preserved verbatim rather than promoted to a
        refusal, because a refusal here would be a behaviour change on a
        path nothing in the tree exercises.
    """
    key = (np.asarray(bvec, dtype=np.float64).tobytes(),
           tuple(int(s) for s in np.ravel(kgrid)), int(nsamples),
           str(method).lower(), int(qmc_reps), int(nmax), bool(is_2d),
           int(seed_offset))
    draw = _DRAW_CACHE.get(key)
    if draw is None:
        draw = tuple(_iter_minibz_voronoi_batches(
            bvec, kgrid, nsamples=nsamples, method=method,
            qmc_reps=qmc_reps, nmax=nmax, is_2d=is_2d,
            seed_offset=seed_offset))
        _DRAW_CACHE[key] = draw
        while len(_DRAW_CACHE) > _DRAW_CACHE_ENTRIES:
            _DRAW_CACHE.popitem(last=False)
    else:
        _DRAW_CACHE.move_to_end(key)
    return list(draw)


def sample_minibz_qpoints(
    geometry, kgrid, *,
    nsamples: int = 2**18,
    method: str = "sobol",
    qmc_reps: int = 10,
    nmax: int = 1,
    is_2d: bool = False,
    stream_reps: bool = False,
):
    """Yield batches of q-points sampled in the mini-BZ Voronoi cell.

    By default, returns the historical list of ``qcart`` arrays (one per
    Sobol replicate, or a single batch in the uniform fallback).  With
    ``stream_reps=True``, returns an iterator over exactly the same arrays,
    so consumers can finish and release one replicate before drawing the
    next instead of stacking ``qmc_reps``.  Both paths consume the same sole
    sampler implementation.

    The arrays are in the format that
    :class:`~vcoul.bulk_3d.Bulk3D` / :class:`~vcoul.slab_2d.Slab2D`
    consume in ``q0_average``.

    Slab geometry (``is_2d``) zeros out the qz component of the returned
    points so callers don't need their own per-dim branch.  Thin wrapper
    over :func:`minibz_voronoi_batches`; ``nmax`` defaults to 1 (the
    historical q=0 head — bit-identical) and is widened to 3 by the
    mini-BZ-averaging path (BGW ``ncell=3``).

    ``geometry`` is a :class:`~vcoul.geometry.CoulombGeometry`; before the
    extraction this took ``(wfn, meta)`` and multiplied ``wfn.blat *
    wfn.bvec`` itself, which is the product the geometry object owns now.
    """
    args = dict(
        nsamples=nsamples, method=method, qmc_reps=qmc_reps,
        nmax=nmax, is_2d=is_2d)
    bvec = np.asarray(geometry.bvec, dtype=np.float64)
    if stream_reps:
        return _iter_minibz_voronoi_batches(bvec, kgrid, **args)
    return minibz_voronoi_batches(bvec, kgrid, **args)


def _sample_q0_minibz_qpoints(
    geometry, kgrid, *,
    nsamples: int,
    method: str,
    qmc_reps: int,
    analytic_sphere: bool,
    is_2d: bool,
    stream_reps: bool = False,
):
    """The one q=0 sampler policy shared by CC, TT, and packed C⊕T."""
    return sample_minibz_qpoints(
        geometry, kgrid, nsamples=nsamples, method=method,
        qmc_reps=qmc_reps, nmax=3,
        is_2d=is_2d, stream_reps=stream_reps)


def minibz_inscribed_sphere_r2(bvec, kgrid, *, is_2d: bool = False) -> float:
    """q0sph2 — squared radius of the largest sphere inscribed in the mini-BZ.

    The mini-BZ is the Voronoi cell of the q-grid; its reciprocal lattice
    is ``b_i / nk_i``.  The nearest Voronoi face sits at half the shortest
    mini-BZ reciprocal vector, so ``q0sph2 = min_{n≠0} |0.5·Σ_i n_i b_i/nk_i|²``
    (Cartesian).  Mirrors BGW ``vcoul_generator.f90:296-312``; the 2D slab
    variant restricts the search to the in-plane replicas (n_3 = 0,
    ``:318-331``).
    """
    bvec = np.asarray(bvec, dtype=np.float64)
    nk = np.asarray([int(s) for s in kgrid], dtype=np.float64)
    b_mini = bvec / nk[:, None]
    if is_2d:
        try:
            u2, v2 = _gauss_reduce_2d_lattice(b_mini[0, :2], b_mini[1, :2])
            b_red = b_mini.copy()
            b_red[0, :2] = u2
            b_red[1, :2] = v2
        except ValueError:
            b_red = b_mini
        rng3 = range(0, 1)
    else:
        b_red = _lll_reduce_3d(b_mini)
        rng3 = range(-3, 4)
    best = np.inf
    for i in range(-3, 4):
        for j in range(-3, 4):
            for k in rng3:
                if i == 0 and j == 0 and k == 0:
                    continue
                fc_cart = 0.5 * (i * b_red[0] + j * b_red[1] + k * b_red[2])
                best = min(best, float(fc_cart @ fc_cart))
    return best


def minibz_coulomb_moment(bvec, kgrid, *, is_2d: bool = False,
                          ndirections: int = 8192) -> np.ndarray:
    r"""Coulomb-weighted second moment ``(3, 3)`` of the mini-BZ Voronoi cell.

    .. math::
        Q_{ab}=\frac{\int_{\mathcal C} d^3q\,v(q)\,q_aq_b}{\int_{\mathcal C} d^3q\,v(q)}
        =\frac{\int d\Omega\,\hat q_a\hat q_b\,R(\hat q)^3/3}{\int d\Omega\,R(\hat q)},
        \qquad v(q)=8\pi/q^2,

    with ``R(qhat)`` the distance from the origin to the cell boundary along
    ``qhat`` (the cell of :func:`wrap_points_to_voronoi`, lattice ``b_i/nk_i``,
    neighbours to ``|n_i| <= 2``).  The radial integrals are exact; the
    angular ones use a Fibonacci sphere.  ``Q`` is the q-scale the q = 0 head
    weights: the metallic head's pair split reads a pair's two-band
    extent on it (``gw.fermi_surface.intraband_pair_fraction``).

    ``is_2d``: the slab cell is the in-plane Wigner--Seitz polygon of the
    mini lattice and ``v`` the Ismail--Beigi kernel at ``q_z = 0``, so
    ``Q_zz = 0``; the integrals use the exact polygon's finest
    Gamma-to-edge Duffy--Gauss rule (the rule of
    :func:`slab_minibz_photon_cubature`), whose radial Jacobian cancels the
    ``1/q`` cusp.
    """
    bvec = np.asarray(bvec, dtype=np.float64)
    if is_2d:
        from vcoul.slab_2d import Slab2D
        zc = Slab2D._truncation_half_height_from_bvec(bvec)
        polygon, _, area = _slab_minibz_wigner_seitz_polygon(bvec, kgrid)
        q, weight, _, _ = _slab_minibz_graded_rule(
            polygon, area, max(_SLAB_MINIBZ_GRADED_ORDERS))
        v, _ = _minibz_kernel_bare(np.zeros(3), q, kind="slab", zc=zc)
        return (np.einsum("n,na,nb->ab", weight * v, q, q)
                / float(np.sum(weight * v)))
    nk = np.asarray([int(s) for s in np.ravel(kgrid)], dtype=np.float64)
    if bvec.shape != (3, 3) or nk.shape != (3,) or np.any(nk < 1):
        raise ValueError("minibz_coulomb_moment needs bvec (3,3) and a 3D kgrid")
    basis = _lll_reduce_3d(bvec / nk[:, None])
    shifts = np.stack(np.meshgrid(*(np.arange(-2, 3),) * 3, indexing="ij"),
                      axis=-1).reshape(-1, 3)
    shifts = shifts[np.any(shifts != 0, axis=1)]
    g = shifts.astype(np.float64) @ basis
    i = np.arange(int(ndirections)) + 0.5
    polar = np.arccos(1.0 - 2.0 * i / float(ndirections))
    azimuth = np.pi * (1.0 + 5.0 ** 0.5) * i
    qhat = np.stack((np.sin(polar) * np.cos(azimuth),
                     np.sin(polar) * np.sin(azimuth), np.cos(polar)), axis=1)
    proj = qhat @ g.T
    dist = np.where(proj > 0.0, 0.5 * np.sum(g * g, axis=1)[None, :]
                    / np.where(proj > 0.0, proj, 1.0), np.inf)
    radius = np.min(dist, axis=1)
    moment = np.einsum("d,da,db->ab", radius ** 3 / 3.0, qhat, qhat)
    return moment / float(np.sum(radius))


def minibz_cell_nodes(bvec, kgrid, *, slab: bool, volume: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(weight, v_weight, v_qq)`` of the directions (and lengths) ``q`` in the cell around Gamma.

    The cell is the Wigner-Seitz cell of the reciprocal lattice ``bvec`` (rows, 1/bohr) over ``kgrid``.
    In three dimensions ``v q q`` depends on the direction alone, and the radial integrals are exact in
    the cell radius (avoiding the ~0.84 % sampling bias of pure Monte Carlo averages of ``1/q^2``);
    the mini-lattice basis is LLL-reduced before building Voronoi half-spaces so unimodularly sheared
    cells are invariant.  In two dimensions (``slab=True``), delegates to the exact Wigner-Seitz
    polygon Duffy-Gauss graded cubature exploiting ``q -> -q`` central symmetry (half the edges,
    doubled weights, ``order=16, angular=16``) to match :meth:`vcoul.Slab2D.q0_average`.
    ``v_weight`` includes ``1 / volume``.
    """
    bvec_arr = np.asarray(bvec, dtype=np.float64)
    kgrid_arr = np.asarray(kgrid, dtype=np.float64)
    if not slab:  # half of the sphere: q and -q are the same
        fine = _lll_reduce_3d(bvec_arr / kgrid_arr[:, None])
        n = np.stack(np.meshgrid(*[np.arange(-3, 4)] * 3, indexing="ij"), -1).reshape(-1, 3)
        planes = n[np.any(n, axis=1)] @ fine
        half = 0.5 * np.sum(planes**2, axis=1)

        def reach(u):
            along = u @ planes.T
            return np.min(np.where(along > 1.0e-12, half / np.maximum(along, 1.0e-12), np.inf), axis=1)

        (z, wz), phi = np.polynomial.legendre.leggauss(64), 2.0 * np.pi * (np.arange(128) + 0.5) / 128
        z, wz, one = 0.5 * (z + 1.0), 0.5 * wz, np.ones(128)
        s = np.sqrt(1.0 - z**2)
        u = np.stack([np.outer(s, np.cos(phi)), np.outer(s, np.sin(phi)), np.outer(z, one)], -1).reshape(-1, 3)
        r, solid = reach(u), np.outer(wz, one * 4.0 * np.pi / 128).reshape(-1)
        cell = solid @ r**3 / 3.0
        return (solid * r**3 / 3.0 / cell, 8.0 * np.pi * solid * r / cell / volume,
                8.0 * np.pi * u[:, :, None] * u[:, None])
    from vcoul.slab_2d import Slab2D
    height = Slab2D._truncation_half_height_from_bvec(bvec_arr)
    polygon, _, polygon_area = _slab_minibz_wigner_seitz_polygon(bvec_arr, kgrid)
    q_cart, weight, _, _ = _slab_minibz_graded_rule(
        polygon, polygon_area, 16, angular=16, half_edges=True,
    )
    q2 = np.sum(q_cart * q_cart, axis=1)
    q = np.sqrt(q2)
    qhat = q_cart / q[:, None]
    vq2 = 8.0 * np.pi * (-np.expm1(-q * height))
    v = vq2 / q2
    return weight, weight * v / volume, vq2[:, None, None] * qhat[:, :, None] * qhat[:, None, :]


def _minibz_kernel_bare(shift_cart, dq_cart, *, kind, alpha=None, zc=None):
    """Bare Coulomb kernel ``8π·[trunc]·[gauss]/|shift+δq|²`` (NO 1/celvol),
    evaluated on a batch of mini-BZ offsets ``dq_cart`` (N,3).  Returns
    (v (N,), len2 (N,)) with ``len2 = |shift+δq|²``.

    ``kind``: ``bulk_3d`` (8π/K²), ``bulk_3d_lr`` (·e^{−K²/4α²}),
    ``slab`` (·f2d), ``slab_lr`` (·f2d·e^{−K²/4α²}); f2d = 1 −
    e^{−zc|K∥|}cos(K_z zc) is the Ismail-Beigi slab truncation.
    """
    K = np.asarray(shift_cart, dtype=np.float64)[None, :] + np.asarray(dq_cart)
    len2 = np.sum(K * K, axis=1)
    len2s = np.where(len2 < 1e-24, 1.0, len2)
    v = 8.0 * np.pi / len2s
    if kind in ("slab", "slab_lr"):
        kxy = np.linalg.norm(K[:, :2], axis=1)
        f2d = 1.0 - np.exp(-zc * kxy) * np.cos(K[:, 2] * zc)
        v = v * f2d
    if kind in ("bulk_3d_lr", "slab_lr"):
        v = v * np.exp(-len2 / (4.0 * alpha ** 2))
    v = np.where(len2 < 1e-24, 0.0, v)
    return v, len2


def apply_transverse_projector(
    K_cart, vector_cart, len2, *, eps_K2: float = 1e-30,
    component_axis: int = -1,
):
    """Apply ``J - K (K·J)/K²`` without materialising a ``3×3`` tensor.

    ``K_cart`` has shape ``(...,3)``.  ``vector_cart`` may carry additional
    right-hand-side axes after the shared ``...`` prefix; ``component_axis``
    names its Cartesian axis.  At a singular direction the geometric action
    is the identity, leaving the physical consumer to own its singular-slot
    policy (periodic direct current subsequently zeros ``G=0``).
    """
    use_jax = any(isinstance(x, (jax.Array, jax.core.Tracer))
                  for x in (K_cart, vector_cart, len2))
    xp = jnp if use_jax else np
    K = xp.asarray(K_cart, dtype=xp.float64)
    vector = xp.asarray(vector_cart)
    if K.ndim < 1 or K.shape[-1] != 3:
        raise ValueError(f"K_cart must have shape (...,3); got {K.shape}.")
    axis = int(component_axis)
    if axis < 0:
        axis += vector.ndim
    if axis < 0 or axis >= vector.ndim or vector.shape[axis] != 3:
        raise ValueError(
            "vector_cart's Cartesian component axis must have extent 3; "
            f"got shape {vector.shape}, component_axis={component_axis}.")
    moved = xp.moveaxis(vector, axis, -1)
    extra = moved.ndim - K.ndim
    if extra < 0 or moved.shape[:K.ndim - 1] != K.shape[:-1]:
        raise ValueError(
            "vector_cart must share K_cart's leading grid/sample axes; "
            f"got K={K.shape}, vector={vector.shape}.")
    K_broadcast = K.reshape(K.shape[:-1] + (1,) * extra + (3,))
    len2_array = xp.asarray(len2, dtype=xp.float64)
    if len2_array.shape != K.shape[:-1]:
        raise ValueError(
            f"len2 must have shape {K.shape[:-1]}; got {len2_array.shape}.")
    len2_safe = xp.where(len2_array > eps_K2, len2_array, 1.0)
    denominator = len2_safe.reshape(
        len2_array.shape + (1,) * extra + (1,))
    longitudinal = (xp.sum(K_broadcast * moved, axis=-1, keepdims=True)
                    / denominator)
    return xp.moveaxis(moved - K_broadcast * longitudinal, -1, axis)


def transverse_projector(K_cart, len2, *, eps_K2: float = 1e-30):
    """``I - Khat Khat`` derived from the matrix-free public action.

    This is the sole transverse-projector formula shared by finite-q photon
    tiles, mini-BZ sampling, and the periodic direct-current Hartree solve.
    The zero-direction row is the identity here; each physical consumer owns
    its own singular-slot policy (periodic direct sets the entire G=0 field
    to zero, whereas an exchange head may replace that slot explicitly).
    """
    use_jax = isinstance(K_cart, (jax.Array, jax.core.Tracer)) or isinstance(
        len2, (jax.Array, jax.core.Tracer))
    xp = jnp if use_jax else np
    K = xp.asarray(K_cart, dtype=xp.float64)
    identity = xp.broadcast_to(xp.eye(3), K.shape[:-1] + (3, 3))
    return apply_transverse_projector(
        K, identity, len2, eps_K2=eps_K2, component_axis=-2)


def _validate_analytic_sphere_kind(kind: str, alpha: float | None) -> None:
    if kind in ("slab", "slab_lr"):
        raise ValueError(
            f"analytic_sphere=True is only valid for 3D kernels ('bulk_3d', 'bulk_3d_lr'); "
            f"got kind={kind!r}"
        )
    if kind == "bulk_3d_lr":
        if alpha is None or not math.isfinite(float(alpha)) or float(alpha) <= 0.0:
            raise ValueError(
                f"analytic_sphere=True with kind='bulk_3d_lr' requires finite alpha > 0; "
                f"got alpha={alpha!r}"
            )
    elif kind != "bulk_3d":
        raise ValueError(f"analytic_sphere=True: unsupported kind {kind!r}")


def _analytic_sphere_bare_head(
    q0sph2, celvol, n_kpts, *, kind: str = "bulk_3d", alpha: float | None = None,
) -> float:
    """Baldereschi-Tosatti bare scalar contribution inside the inscribed sphere."""
    _validate_analytic_sphere_kind(kind, alpha)
    if kind == "bulk_3d_lr":
        r0 = math.sqrt(float(q0sph2))
        a = float(alpha)
        return (
            (4.0 * float(celvol) * float(n_kpts) / math.sqrt(math.pi))
            * a * math.erf(r0 / (2.0 * a))
        )
    return (4.0 * math.sqrt(float(q0sph2)) * float(celvol) * float(n_kpts)
            / math.pi)


def _lll_reduce_3d(basis: np.ndarray, delta: float = 0.99) -> np.ndarray:
    """Return an LLL-reduced basis (rows) for a nonsingular 3-D lattice.

    Leaves already-orthogonal bases untouched (preserving Sobol axis order on
    cubic/tetragonal/orthorhombic cells) and otherwise applies unimodular
    integer row operations (``|det U| == 1``) so small replica shells capture
    every Voronoi facet even on skewed/anisotropic k-grids.
    """
    B = np.asarray(basis, dtype=np.float64).copy()
    if B.shape != (3, 3):
        raise ValueError(f"3-D lattice basis must have shape (3, 3); got {B.shape}")
    if not np.all(np.isfinite(B)):
        raise ValueError("3-D lattice basis contains non-finite values")
    norms = np.linalg.norm(B, axis=1)
    if np.any(norms == 0.0) or abs(float(np.linalg.det(B))) <= 1.0e-30 * float(np.prod(norms)):
        return B
    # Fast-path: orthogonal bases already have exact nmax=1 Voronoi cells.
    if (abs(float(np.dot(B[0], B[1]))) <= 1.0e-12 * norms[0] * norms[1]
            and abs(float(np.dot(B[0], B[2]))) <= 1.0e-12 * norms[0] * norms[2]
            and abs(float(np.dot(B[1], B[2]))) <= 1.0e-12 * norms[1] * norms[2]):
        return np.ascontiguousarray(B, dtype=np.float64)

    def _gram_schmidt(M: np.ndarray):
        ortho = np.zeros((3, 3), dtype=np.float64)
        mu = np.zeros((3, 3), dtype=np.float64)
        norm2 = np.zeros(3, dtype=np.float64)
        for i in range(3):
            v = M[i].copy()
            for j in range(i):
                if norm2[j] > 0.0:
                    mu[i, j] = float(np.dot(M[i], ortho[j])) / norm2[j]
                    v = v - mu[i, j] * ortho[j]
            ortho[i] = v
            norm2[i] = float(np.dot(v, v))
        return ortho, mu, norm2

    _, mu, norm2 = _gram_schmidt(B)
    k = 1
    for _ in range(128):
        if k >= 3:
            break
        for j in range(k - 1, -1, -1):
            if abs(mu[k, j]) > 0.5:
                q = int(np.rint(mu[k, j]))
                if q != 0:
                    B[k] = B[k] - float(q) * B[j]
                    _, mu, norm2 = _gram_schmidt(B)
        if norm2[k] >= (delta - mu[k, k - 1] ** 2) * norm2[k - 1]:
            k += 1
        else:
            B[[k, k - 1]] = B[[k - 1, k]]
            _, mu, norm2 = _gram_schmidt(B)
            k = max(k - 1, 1)
    return np.ascontiguousarray(B, dtype=np.float64)


def _gauss_reduce_2d_lattice(a: np.ndarray, b: np.ndarray):
    """Return a Gauss-reduced basis for one nonsingular 2-D lattice."""
    u = np.asarray(a, dtype=np.float64).copy()
    v = np.asarray(b, dtype=np.float64).copy()
    if u.shape != (2,) or v.shape != (2,):
        raise ValueError("2-D lattice vectors must both have shape (2,)")
    scale = max(float(np.linalg.norm(u)), float(np.linalg.norm(v)))
    if (not np.all(np.isfinite(u)) or not np.all(np.isfinite(v))
            or scale == 0.0
            or abs(_det2(u, v))
            <= 128.0 * np.finfo(np.float64).eps * scale * scale):
        raise ValueError("slab mini-BZ in-plane lattice is singular")
    for _ in range(64):
        if float(v @ v) < float(u @ u):
            u, v = v, u
        multiple = int(np.rint(float(u @ v) / float(u @ u)))
        if multiple == 0:
            return u, v
        v = v - float(multiple) * u
    raise RuntimeError("2-D Gauss lattice reduction did not converge")


def _det2(left: np.ndarray, right: np.ndarray) -> float:
    """Oriented 2-D determinant without NumPy's deprecated 2-vector cross."""
    return float(left[0] * right[1] - left[1] * right[0])


def _polygon_signed_twice_area(polygon: np.ndarray) -> float:
    """One deterministic reduction for issuing and authenticating an area.

    Exact receipt validation compares the issued float bit-for-bit.  Using a
    Python scalar reduction while issuing and ``np.sum`` while validating can
    differ by one rounding bit on an otherwise valid oblique cell (CrI3 is a
    concrete example), so both sites must call this owner.
    """
    return float(sum(
        _det2(left, right)
        for left, right in zip(polygon, np.roll(polygon, -1, axis=0))))


def _clip_polygon_half_plane(
    polygon: np.ndarray, normal: np.ndarray, offset: float, *,
    inside_tol: float, point_tol: float,
) -> np.ndarray:
    """Sutherland--Hodgman clip against ``x.normal <= offset``."""
    if polygon.shape[0] == 0:
        return polygon
    out = []
    previous = polygon[-1]
    previous_value = float(previous @ normal) - float(offset)
    previous_inside = previous_value <= inside_tol
    for current in polygon:
        current_value = float(current @ normal) - float(offset)
        current_inside = current_value <= inside_tol
        if current_inside != previous_inside:
            denominator = previous_value - current_value
            if denominator == 0.0:
                raise RuntimeError("degenerate mini-BZ half-plane crossing")
            fraction = previous_value / denominator
            out.append(previous + fraction * (current - previous))
        if current_inside:
            out.append(current)
        previous = current
        previous_value = current_value
        previous_inside = current_inside
    if not out:
        return np.empty((0, 2), dtype=np.float64)
    clipped = np.asarray(out, dtype=np.float64)
    keep = np.ones(clipped.shape[0], dtype=bool)
    for i in range(clipped.shape[0]):
        if np.linalg.norm(clipped[i] - clipped[i - 1]) <= point_tol:
            keep[i] = False
    return clipped[keep]


def _slab_minibz_wigner_seitz_polygon(bvec, kgrid):
    """Return the true mini-lattice WS polygon, lattice rows, and area.

    ``bvec`` has already passed the canonical :class:`vcoul.Slab2D`
    orientation check.  This geometry helper owns only the two-dimensional
    Voronoi construction and deliberately makes no second slab decision.
    """
    bvec = np.asarray(bvec, dtype=np.float64)
    kg = tuple(int(v) for v in kgrid)
    if bvec.shape != (3, 3):
        raise ValueError(f"bvec must be (3,3); got {bvec.shape}")
    if len(kg) != 3 or any(v <= 0 for v in kg):
        raise ValueError(
            f"kgrid must contain three positive integers; got {kgrid}")
    if kg[2] != 1:
        raise ValueError(
            "slab polygon cubature requires Nkz=1; got "
            f"kgrid={kg}")
    if not np.all(np.isfinite(bvec)):
        raise ValueError("slab polygon cubature requires finite bvec rows")

    # The mini reciprocal lattice itself owns the Voronoi cell.  Reducing a
    # parent-cell WS polygon and scaling it afterward is wrong on an
    # anisotropic k-grid because Voronoi construction and anisotropic scaling
    # do not commute.
    g1 = bvec[0, :2] / float(kg[0])
    g2 = bvec[1, :2] / float(kg[1])
    u, v = _gauss_reduce_2d_lattice(g1, g2)
    w = v - u if float(u @ v) >= 0.0 else v + u

    radius = 2.0 * (float(np.linalg.norm(u)) + float(np.linalg.norm(v)))
    polygon = np.asarray(
        ((-radius, -radius), (radius, -radius),
         (radius, radius), (-radius, radius)), dtype=np.float64)
    scale = max(float(np.linalg.norm(u)), float(np.linalg.norm(v)))
    length_tol = 4096.0 * np.finfo(np.float64).eps * scale
    halfplane_tol = length_tol * scale
    for normal in (u, -u, v, -v, w, -w):
        polygon = _clip_polygon_half_plane(
            polygon, normal, 0.5 * float(normal @ normal),
            inside_tol=halfplane_tol, point_tol=length_tol)
        if polygon.shape[0] < 3:
            raise RuntimeError("mini-BZ half-plane intersection became empty")

    if polygon.shape[0] not in (4, 6):
        raise RuntimeError(
            "a nonsingular 2-D lattice Voronoi cell must have four or six "
            f"vertices after clipping +/-u,+/-v,+/-w; got {polygon.shape[0]}")
    signed_twice_area = _polygon_signed_twice_area(polygon)
    if signed_twice_area < 0.0:
        polygon = polygon[::-1].copy()
        signed_twice_area = -signed_twice_area
    if signed_twice_area <= 0.0:
        raise RuntimeError("slab mini-BZ polygon has nonpositive area")

    edge_lengths = np.linalg.norm(
        np.roll(polygon, -1, axis=0) - polygon, axis=1)
    origin_edge_margins = np.asarray([
        _det2(right - left, -left)
        for left, right in zip(polygon, np.roll(polygon, -1, axis=0))])
    if (np.any(edge_lengths <= length_tol)
            or np.any(origin_edge_margins <= halfplane_tol)):
        raise RuntimeError(
            "slab mini-BZ polygon is not strictly CCW with positive edges "
            "and Gamma in its interior")

    central_error = max(
        min(float(np.linalg.norm(point + partner)) for partner in polygon)
        for point in polygon)
    if central_error > length_tol:
        raise RuntimeError(
            "slab mini-BZ polygon failed central symmetry: "
            f"max vertex-pair defect={central_error:.3e}")

    polygon_area = 0.5 * signed_twice_area
    lattice_area = abs(_det2(g1, g2))
    area_relative_error = abs(polygon_area - lattice_area) / lattice_area
    if area_relative_error > 2.0e-12:
        raise RuntimeError(
            "slab mini-BZ polygon failed its Voronoi cell-area identity: "
            f"polygon={polygon_area:.17e}, lattice={lattice_area:.17e}, "
            f"relative_error={area_relative_error:.3e}")
    return polygon, np.asarray((g1, g2), dtype=np.float64), polygon_area


def _slab_minibz_graded_rule(
    polygon, polygon_area, order, *,
    angular: int = _SLAB_MINIBZ_GRADED_ANGULAR,
    half_edges: bool = False,
):
    """Duffy rule with ``order`` Gauss points per geometric radial panel.

    ``q(r,s)=r*((1-s)*v_i+s*v_{i+1})`` has Jacobian
    ``r*|v_i x v_{i+1}|``, cancelling the slab kernel's integrable
    ``1/|q|`` cusp. Interior Gauss nodes never evaluate the origin; the
    geometric radial panels also resolve a screened near-Gamma scale.
    When ``half_edges=True``, integrates over the first half of the centrally
    symmetric polygon's edges with doubled weights (exact for even integrands
    in ``q``).
    """
    panels = [gauss_legendre_interval(int(order), lo, hi) for lo, hi in zip(
        _SLAB_MINIBZ_GRADED_PANELS[:-1], _SLAB_MINIBZ_GRADED_PANELS[1:])]
    s_nodes, s_weights = gauss_legendre_interval(int(angular), 0.0, 1.0)
    return _slab_minibz_duffy_rule(
        polygon, polygon_area,
        np.concatenate([p[0] for p in panels]),
        np.concatenate([p[1] for p in panels]), s_nodes, s_weights,
        half_edges=half_edges)


def _slab_minibz_duffy_rule(polygon, polygon_area, r_nodes, r_weights,
                            s_nodes, s_weights, *, half_edges: bool = False):
    """Normalized Γ-to-edge Duffy rule on given radial and edge nodes."""
    r, s = np.meshgrid(r_nodes, s_nodes, indexing="ij")
    wr, ws = np.meshgrid(r_weights, s_weights, indexing="ij")
    edges = list(zip(polygon, np.roll(polygon, -1, axis=0)))
    if half_edges:
        if len(edges) % 2 != 0:
            raise RuntimeError(
                f"half_edges requires an even centrally symmetric polygon; got {len(edges)} edges")
        edges = edges[:len(edges) // 2]
        edge_scale = 2.0
    else:
        edge_scale = 1.0
    q_parts = []
    w_parts = []
    for left, right in edges:
        cross = abs(_det2(left, right))
        q2 = r[..., None] * (
            (1.0 - s)[..., None] * left + s[..., None] * right)
        w2 = edge_scale * wr * ws * r * cross
        q_parts.append(q2.reshape(-1, 2))
        w_parts.append(w2.reshape(-1))
    qxy = np.concatenate(q_parts, axis=0)
    average_weights = (
        np.concatenate(w_parts, axis=0) / float(polygon_area))
    q_cart = np.zeros((qxy.shape[0], 3), dtype=np.float64)
    q_cart[:, :2] = qxy
    weight_sum_defect = abs(float(np.sum(average_weights)) - 1.0)
    weighted_centroid = np.sum(
        average_weights[:, None] * q_cart, axis=0)
    if weight_sum_defect > 4.0e-15:
        raise RuntimeError("polygon cubature weights do not sum to one")
    q_scale = max(float(np.max(np.linalg.norm(q_cart[:, :2], axis=1))),
                  np.finfo(np.float64).tiny)
    if not half_edges and float(np.linalg.norm(weighted_centroid)) > 2.0e-13 * q_scale:
        raise RuntimeError(
            "polygon cubature failed its weighted-centroid identity: "
            f"|sum(w*q)|={np.linalg.norm(weighted_centroid):.3e}")
    return q_cart, average_weights, weight_sum_defect, weighted_centroid


#: method -> (ladder orders, rule builder, radial x edge nodes per triangle).
_SLAB_MINIBZ_RULES = {
    _SLAB_MINIBZ_GRADED_METHOD: (
        _SLAB_MINIBZ_GRADED_ORDERS, _slab_minibz_graded_rule,
        lambda order: (len(_SLAB_MINIBZ_GRADED_PANELS) - 1) * order
        * _SLAB_MINIBZ_GRADED_ANGULAR),
}


def _photon_D_raw(q_cart, *, kind, zc):
    """Bare Coulomb-gauge block on logical, nonzero q rows only."""
    q_valid = np.asarray(q_cart, dtype=np.float64)
    v, q2 = _minibz_kernel_bare(
        np.zeros(3), q_valid, kind=kind, zc=zc)
    transverse = transverse_projector(q_valid, q2)
    D_raw = np.zeros((q_valid.shape[0], 4, 4), dtype=np.float64)
    D_raw[:, 0, 0] = v
    D_raw[:, 1:, 1:] = (
        COULOMB_GAUGE_TT_SIGN * v[:, None, None] * transverse)
    return D_raw, q2


def bulk_photon_D_raw(q_cart):
    """Bare bulk C⊕T kernel on nonzero Cartesian mini-BZ points."""
    return _photon_D_raw(q_cart, kind="bulk_3d", zc=None)


def _slab_minibz_receipt_digest(receipt) -> str:
    """Digest every receipt field and payload; ndarray flags are not trust."""
    digest = hashlib.sha256()

    def _add_array(name, value):
        array = np.asarray(value)
        digest.update(name.encode("ascii") + b"\0")
        digest.update(array.dtype.str.encode("ascii") + b"\0")
        digest.update(np.asarray(array.shape, dtype="<i8").tobytes())
        digest.update(np.ascontiguousarray(array).tobytes())

    digest.update(receipt.method.encode("utf-8") + b"\0")
    _add_array("orders", receipt.orders)
    _add_array("reciprocal_lattice_rows", receipt.reciprocal_lattice_rows)
    _add_array("kgrid", receipt.kgrid)
    _add_array("mini_lattice_rows", receipt.mini_lattice_rows)
    _add_array("polygon_vertices", receipt.polygon_vertices)
    _add_array("polygon_area", receipt.polygon_area)
    _add_array("slab_zc", receipt.slab_zc)
    _add_array("cell_volume", receipt.cell_volume)
    _add_array("physical_counts", receipt.physical_counts)
    _add_array("padded_counts", receipt.padded_counts)
    _add_array("weight_sum_defects", receipt.weight_sum_defects)
    _add_array("weighted_q_centroids", receipt.weighted_q_centroids)
    for index, chunk in enumerate(receipt.chunks):
        _add_array(f"chunk_{index}_order", chunk.order)
        _add_array(f"chunk_{index}_physical_count", chunk.physical_count)
        _add_array(f"chunk_{index}_q_cart", chunk.q_cart)
        _add_array(f"chunk_{index}_D_raw", chunk.D_raw)
        _add_array(f"chunk_{index}_sample_weight", chunk.sample_weight)
    return digest.hexdigest()


def slab_minibz_photon_cubature(
    kernel, geometry, kgrid,
) -> SlabMinibzPhotonReceipt:
    """Issue the fixed exact-WS slab photon cubature receipt.

    There is no method token, order dial, or caller-supplied geometry fact on
    this surface.  The service constructs the true mini-lattice Voronoi cell,
    triangulates Gamma to every edge and uses seven geometric radial panels
    with 16/24/32 Gauss points per panel and 32 along each edge. The panels
    resolve the small radial scale in screened scalar and photon heads;
    bare heads are their zero-response limit. Normalized weights and
    padded/physical solve counts are bound into one provider-issued result.
    Raw ``D`` carries no cell-volume factor.
    """
    return _issue_slab_minibz_receipt(
        kernel, geometry, kgrid, _SLAB_MINIBZ_GRADED_METHOD)


def slab_minibz_graded_photon_cubature(
    kernel, geometry, kgrid,
) -> SlabMinibzPhotonReceipt:
    """The canonical graded receipt, also used by the direct photon head."""
    return slab_minibz_photon_cubature(kernel, geometry, kgrid)


#: Bounded cache of validated immutable slab mini-BZ receipts (zero GPU HBM).
_SLAB_RECEIPT_CACHE: "collections.OrderedDict" = collections.OrderedDict()
_SLAB_RECEIPT_CACHE_ENTRIES = 4


def _issue_slab_minibz_receipt(kernel, geometry, kgrid, method):
    """Build, digest and validate one receipt of a registered rule family."""
    from vcoul.slab_2d import Slab2D
    if type(kernel) is not Slab2D:
        raise TypeError(
            "slab_minibz_photon_cubature needs the exact Slab2D kernel "
            "returned by get_kernel(2)")
    orders, rule, nodes_per_triangle = _SLAB_MINIBZ_RULES[method]

    bvec = np.ascontiguousarray(geometry.bvec, dtype=np.float64)
    kg = tuple(int(v) for v in kgrid)
    zc = kernel.truncation_half_height(geometry)
    cell_volume = float(geometry.cell_volume)
    if not np.isfinite(cell_volume) or cell_volume <= 0.0:
        raise ValueError(
            "slab photon cubature requires a finite positive cell_volume; "
            f"got {cell_volume}")
    cache_key = (bvec.tobytes(), cell_volume, kg, method, orders)
    cached = _SLAB_RECEIPT_CACHE.get(cache_key)
    if cached is not None:
        _SLAB_RECEIPT_CACHE.move_to_end(cache_key)
        return cached
    polygon, mini_lattice, polygon_area = (
        _slab_minibz_wigner_seitz_polygon(bvec, kg))
    padded_count = int(polygon.shape[0]) * nodes_per_triangle(max(orders))

    chunks = []
    physical_counts = []
    weight_defects = []
    weighted_centroids = []
    for order in orders:
        q_valid, weight_valid, defect, centroid = (
            rule(polygon, polygon_area, order))
        physical_count = int(q_valid.shape[0])
        D_valid, _ = _photon_D_raw(q_valid, kind="slab", zc=zc)

        q_chunk = np.zeros((padded_count, 3), dtype=np.float64)
        D_chunk = np.zeros((padded_count, 4, 4), dtype=np.float64)
        sample_weight = np.zeros(padded_count, dtype=np.float64)
        q_chunk[:physical_count] = q_valid
        D_chunk[:physical_count] = D_valid
        sample_weight[:physical_count] = weight_valid
        for array in (q_chunk, D_chunk, sample_weight):
            array.setflags(write=False)

        centroid_tuple = tuple(float(v) for v in centroid)
        chunks.append(_SlabMinibzPhotonChunk(
            order=int(order), q_cart=q_chunk, D_raw=D_chunk,
            physical_count=physical_count, sample_weight=sample_weight))
        physical_counts.append(physical_count)
        weight_defects.append(float(defect))
        weighted_centroids.append(centroid_tuple)

    def _rows(values):
        return tuple(tuple(float(x) for x in row) for row in values)

    receipt = SlabMinibzPhotonReceipt(
        method=method,
        orders=orders,
        reciprocal_lattice_rows=_rows(bvec),
        kgrid=kg,
        mini_lattice_rows=_rows(mini_lattice),
        polygon_vertices=_rows(polygon),
        polygon_area=polygon_area,
        slab_zc=zc,
        cell_volume=cell_volume,
        physical_counts=tuple(physical_counts),
        padded_counts=(padded_count,) * len(orders),
        weight_sum_defects=tuple(weight_defects),
        weighted_q_centroids=tuple(weighted_centroids),
        chunks=tuple(chunks),
        _issue_token=_SLAB_MINIBZ_RECEIPT_TOKEN,
    )
    # Every geometric, weight-sum, centroid, dtype, and zero-pad invariant was
    # enforced while constructing ``receipt`` above; binding ``_provider_digest``
    # here authenticates it for any downstream ``validate_slab_minibz_photon_receipt``
    # check without rebuilding and re-hashing all 96k Duffy-Gauss nodes a second time.
    object.__setattr__(
        receipt, "_provider_digest", _slab_minibz_receipt_digest(receipt))
    _SLAB_RECEIPT_CACHE[cache_key] = receipt
    while len(_SLAB_RECEIPT_CACHE) > _SLAB_RECEIPT_CACHE_ENTRIES:
        _SLAB_RECEIPT_CACHE.popitem(last=False)
    return receipt


def validate_slab_minibz_photon_receipt(
    receipt,
) -> SlabMinibzPhotonReceipt:
    """Non-virtual validation of an exact provider-issued receipt."""
    if type(receipt) is not SlabMinibzPhotonReceipt:
        raise TypeError(
            "production slab photon cubature requires the exact provider "
            "receipt type SlabMinibzPhotonReceipt; subclasses, proxies, and "
            f"caller-labelled payloads are refused (got {type(receipt).__name__})")
    if receipt._provider_token is not _SLAB_MINIBZ_RECEIPT_TOKEN:
        raise TypeError(
            "SlabMinibzPhotonReceipt was not issued by "
            "slab_minibz_photon_cubature")
    _require_slab_minibz_photon_receipt(receipt)
    return receipt


def _require_slab_minibz_photon_receipt(receipt) -> None:
    """Validate every small fact bound into one provider-issued receipt."""
    if receipt.method not in _SLAB_MINIBZ_RULES:
        raise ValueError(
            "exact slab photon receipt carries the wrong cubature method")
    orders, rule, nodes_per_triangle = _SLAB_MINIBZ_RULES[receipt.method]
    if receipt.orders != orders:
        raise ValueError(
            "exact slab photon receipt must carry its method's fixed ladder")
    bvec = np.asarray(receipt.reciprocal_lattice_rows, dtype=np.float64)
    mini = np.asarray(receipt.mini_lattice_rows, dtype=np.float64)
    polygon = np.asarray(receipt.polygon_vertices, dtype=np.float64)
    kg = receipt.kgrid
    if (type(kg) is not tuple or len(kg) != 3
            or any(type(value) is not int or value <= 0 for value in kg)
            or kg[2] != 1
            or bvec.shape != (3, 3)
            or mini.shape != (2, 2)
            or polygon.ndim != 2 or polygon.shape[1] != 2
            or polygon.shape[0] not in (4, 6)
            or not np.all(np.isfinite(bvec))
            or not np.all(np.isfinite(mini))
            or not np.all(np.isfinite(polygon))
            or not np.isfinite(receipt.slab_zc)
            or receipt.slab_zc <= 0.0
            or not np.isfinite(receipt.cell_volume)
            or receipt.cell_volume <= 0.0):
        raise ValueError(
            "exact slab photon receipt carries invalid lattice/polygon rows")
    from vcoul.geometry import CoulombGeometry
    from vcoul.slab_2d import Slab2D
    expected_zc = Slab2D.truncation_half_height(CoulombGeometry(
        bvec=bvec, cell_volume=receipt.cell_volume))
    expected_polygon, expected_mini, expected_area = (
        _slab_minibz_wigner_seitz_polygon(bvec, kg))
    if (receipt.slab_zc != expected_zc
            or not np.array_equal(mini, expected_mini)
            or not np.array_equal(polygon, expected_polygon)):
        raise ValueError(
            "exact slab photon receipt geometry differs from the service "
            "Wigner-Seitz construction")
    crosses = np.asarray([
        _det2(left, right)
        for left, right in zip(polygon, np.roll(polygon, -1, axis=0))])
    polygon_area = 0.5 * _polygon_signed_twice_area(polygon)
    lattice_area = abs(_det2(mini[0], mini[1]))
    if (np.any(crosses <= 0.0)
            or not np.isfinite(receipt.polygon_area)
            or receipt.polygon_area != polygon_area
            or receipt.polygon_area != expected_area
            or abs(polygon_area - lattice_area) / lattice_area > 2.0e-12):
        raise ValueError(
            "exact slab photon receipt failed its CCW/area identity")

    n_orders = len(orders)
    fields = (
        receipt.physical_counts, receipt.padded_counts,
        receipt.weight_sum_defects, receipt.weighted_q_centroids,
        receipt.chunks)
    if any(len(values) != n_orders for values in fields):
        raise ValueError(
            "exact slab photon receipt does not contain three complete rules")
    for chunk in receipt.chunks:
        if (type(chunk) is not _SlabMinibzPhotonChunk
                or type(chunk.q_cart) is not np.ndarray
                or type(chunk.D_raw) is not np.ndarray
                or type(chunk.sample_weight) is not np.ndarray):
            raise TypeError(
                "exact slab photon receipt chunks require the provider's "
                "exact chunk and ndarray payload types")
    if (type(receipt._provider_digest) is not str
            or len(receipt._provider_digest) != 64
            or receipt._provider_digest
            != _slab_minibz_receipt_digest(receipt)):
        raise ValueError(
            "exact slab photon receipt payload or metadata changed after "
            "provider issuance")
    expected_physical = tuple(
        int(polygon.shape[0]) * nodes_per_triangle(order) for order in orders)
    expected_padded = (max(expected_physical),) * n_orders
    if (receipt.physical_counts != expected_physical
            or receipt.padded_counts != expected_padded):
        raise ValueError(
            "exact slab photon receipt physical/padded solve counts drifted")
    for index, chunk in enumerate(receipt.chunks):
        physical = expected_physical[index]
        padded = expected_padded[index]
        q = np.asarray(chunk.q_cart)
        D = np.asarray(chunk.D_raw)
        weight = np.asarray(chunk.sample_weight)
        expected_q, expected_weight, defect, centroid = rule(
            expected_polygon, receipt.polygon_area, orders[index])
        expected_D, _ = _photon_D_raw(
            expected_q, kind="slab", zc=receipt.slab_zc)
        if (chunk.order != receipt.orders[index]
                or chunk.physical_count != physical
                or q.shape != (padded, 3)
                or D.shape != (padded, 4, 4)
                or weight.shape != (padded,)
                or q.dtype != np.dtype(np.float64)
                or D.dtype != np.dtype(np.float64)
                or weight.dtype != np.dtype(np.float64)
                or not np.array_equal(q[:physical], expected_q)
                or not np.array_equal(D[:physical], expected_D)
                or not np.array_equal(weight[:physical], expected_weight)
                or np.any(q[physical:] != 0.0)
                or np.any(D[physical:] != 0.0)
                or np.any(weight[physical:] != 0.0)
                or receipt.weight_sum_defects[index] != defect
                or receipt.weighted_q_centroids[index]
                != tuple(float(v) for v in centroid)
                or defect > 4.0e-15):
            raise ValueError(
                "exact slab photon receipt chunk diagnostics do not match "
                f"the bound order {receipt.orders[index]}")


def iter_minibz_photon_samples(
    kernel,
    geometry,
    kgrid,
    *,
    nsamples: int = 2**18,
    method: str = "sobol",
    qmc_reps: int = 10,
    analytic_sphere: bool = False,
    chunk_size: int = 2**15,
):
    """Stream q and the raw bare Coulomb-gauge ``C⊕T`` kernel at q=0.

    The fixed basis is ``(C, Tx, Ty, Tz)`` and, for every valid Cartesian
    mini-BZ sample ``q``, the returned real ``D_raw`` obeys

    ``D_CC = v(q)``, ``D_TT = -v(q) (I - qhat qhat)``,
    ``D_CT = D_TC = 0``.

    ``v`` is the existing bulk/slab mini-BZ bare kernel in **bare units**:
    no ``1 / cell_volume`` is applied.  Draw geometry, seeds,
    Sobol demotion, slab ``qz=0``, and the ``nmax=1`` versus ``nmax=3``
    ``analytic_sphere`` policy all route through the sampler used by
    :meth:`Bulk3D.q0_average` and :meth:`Slab2D.q0_average`.  The projector
    is evaluated from runtime q directions with NumPy; there is no
    direction-specialized JIT family.

    Returns
    -------
    iterator
        Each item is
        ``(rep, start, stop, q_cart, D_raw, valid_count, mc_weight,
        analytic_D_raw)``.  ``q_cart`` has fixed shape ``(chunk_size, 3)``
        and ``D_raw`` fixed shape ``(chunk_size, 4, 4)``; both are host
        ``float64`` NumPy arrays.  The final chunk is zero padded and
        ``valid_count = stop - start``.  Invalid rows have zero q, zero D,
        and zero weight, and are never evaluated by the singular kernel.

        Accumulate one replicate as
        ``sum(mc_weight * completed_integrand) / sum(valid_count)``.  For the
        *linear bare-kernel parity only*, add the yielded
        ``analytic_D_raw`` values; the addend is nonzero only in the first
        chunk of a 3D ``analytic_sphere`` replicate.  It is deliberately
        separate because it is not a screened coupled solve inside the
        excised sphere.  ``rep`` lets the caller finish each completed
        integrand before averaging equally over replicates; no replicate
        stack is materialized.

    Notes
    -----
    Memory is ``O(nsamples * 3 + chunk_size * 16)`` for one replicate and is
    independent of ``qmc_reps``.  A 0-D box has no finite-q mini-BZ and
    refuses.  This surface accepts only ``sobol``, ``auto``, and ``uniform``;
    unlike the legacy sampler, an unknown token cannot silently mean uniform.
    """
    try:
        sys_dim = int(kernel.sys_dim)
    except (AttributeError, TypeError, ValueError) as exc:
        raise TypeError(
            "iter_minibz_photon_samples needs a vcoul kernel from "
            "get_kernel(sys_dim)") from exc
    if sys_dim == 0:
        raise NotImplementedError(
            "iter_minibz_photon_samples: a 0-D box is Gamma-only and has "
            "no finite-q mini-BZ sample policy")
    if sys_dim not in (2, 3):
        raise ValueError(
            f"iter_minibz_photon_samples: kernel sys_dim={sys_dim!r}; "
            "expected 2 (slab) or 3 (bulk)")

    draw_method = str(method).lower()
    if draw_method not in ("sobol", "auto", "uniform"):
        raise ValueError(
            f"iter_minibz_photon_samples: method={method!r} unsupported; "
            "expected 'sobol', 'auto', or 'uniform'")
    if int(nsamples) <= 0:
        raise ValueError("iter_minibz_photon_samples: nsamples must be positive")
    if int(qmc_reps) <= 0:
        raise ValueError("iter_minibz_photon_samples: qmc_reps must be positive")
    if int(chunk_size) <= 0:
        raise ValueError("iter_minibz_photon_samples: chunk_size must be positive")
    kg = tuple(int(s) for s in kgrid)
    if len(kg) != 3 or any(s <= 0 for s in kg):
        raise ValueError(
            f"iter_minibz_photon_samples: kgrid={kgrid!r}; expected three "
            "positive integers")

    is_2d = sys_dim == 2
    bvec = np.asarray(geometry.bvec, dtype=np.float64)
    if bvec.shape != (3, 3):
        raise ValueError(
            f"iter_minibz_photon_samples: geometry.bvec shape={bvec.shape}; "
            "expected (3, 3)")
    zc = kernel.truncation_half_height(geometry) if is_2d else None
    kind = "slab" if is_2d else "bulk_3d"
    q0sph2 = minibz_inscribed_sphere_r2(bvec, kg, is_2d=is_2d)

    analytic_D = np.zeros((4, 4), dtype=np.float64)
    if analytic_sphere and not is_2d:
        analytic = _analytic_sphere_bare_head(
            q0sph2, geometry.cell_volume, int(np.prod(kg)))
        analytic_D[0, 0] = analytic
        analytic_D[1:, 1:] = (
            COULOMB_GAUGE_TT_SIGN * np.eye(3)
            * ((2.0 / 3.0) * analytic))
    zero_analytic_D = np.zeros_like(analytic_D)

    def _chunks():
        q_reps = _sample_q0_minibz_qpoints(
            geometry, kg, nsamples=int(nsamples), method=draw_method,
            qmc_reps=int(qmc_reps), analytic_sphere=bool(analytic_sphere),
            is_2d=is_2d, stream_reps=True)
        for rep, q_rep in enumerate(q_reps):
            q_rep = np.asarray(q_rep, dtype=np.float64)
            n_rep = int(q_rep.shape[0])
            for start in range(0, n_rep, int(chunk_size)):
                stop = min(start + int(chunk_size), n_rep)
                valid_count = stop - start
                q_valid = q_rep[start:stop]

                # Evaluate only the logical rows.  Padding is appended after
                # the singular bare-kernel call and is therefore inert.
                D_valid, q2 = _photon_D_raw(q_valid, kind=kind, zc=zc)

                q_chunk = np.zeros((int(chunk_size), 3), dtype=np.float64)
                D_chunk = np.zeros(
                    (int(chunk_size), 4, 4), dtype=np.float64)
                mc_weight = np.zeros(int(chunk_size), dtype=np.float64)
                q_chunk[:valid_count] = q_valid
                D_chunk[:valid_count] = D_valid
                if analytic_sphere and not is_2d:
                    mc_weight[:valid_count] = (q2 > q0sph2)
                else:
                    mc_weight[:valid_count] = 1.0

                yield (
                    rep, start, stop, q_chunk, D_chunk, valid_count,
                    mc_weight,
                    analytic_D.copy() if start == 0 else zero_analytic_D.copy(),
                )

    return _chunks()


def _minibz_reduce_batches(
    shift_cart, dq_batches, *,
    kind: str,
    q0sph2: float,
    alpha: float | None,
    zc: float | None,
    analytic_sphere: bool,
    adaptive: bool,
    n_coarse: int,
    eval_batch,
    analytic_term=0.0,
):
    """Shared BGW two-branch mini-BZ reduction (analytic sphere vs adaptive MC)."""
    shift = np.asarray(shift_cart, dtype=np.float64)
    len_shift2 = float(np.dot(shift, shift))
    head_branch = (len_shift2 < 1e-12) and analytic_sphere
    per_batch = []
    for dq in dq_batches:
        dq = np.asarray(dq, dtype=np.float64)
        n_tot = dq.shape[0]
        v, len2 = _minibz_kernel_bare(shift, dq, kind=kind, alpha=alpha, zc=zc)
        if head_branch:
            w = np.where(len2 > q0sph2, v, 0.0)
            val = eval_batch(shift, dq, w, len2, n_tot) + analytic_term
        else:
            if adaptive and len_shift2 > 1e-12:
                n_q = max(1, min(int(round(n_coarse * 4.0 * q0sph2 / len_shift2)), n_tot))
            else:
                n_q = n_tot
            val = eval_batch(shift, dq[:n_q], v[:n_q], len2[:n_q], n_q)
        per_batch.append(val)
    return per_batch


def minibz_average(
    shift_cart, dq_batches, *,
    kind: str,
    celvol: float,
    n_kpts: int,
    q0sph2: float,
    alpha: float | None = None,
    zc: float | None = None,
    analytic_sphere: bool = False,
    adaptive: bool = True,
    n_coarse: int = 250_000,
) -> float:
    """Mini-BZ Voronoi cell average ``<v(shift+δq)>_mBZ`` in bare units (no ``1/celvol``).

    Two BGW branches (``Common/minibzaverage.f90:35-186``): Baldereschi-Tosatti
    analytic inscribed-sphere split when ``|shift|² < 1e-12`` and ``analytic_sphere``
    (3D only), or adaptive MC on the first ``N_Q`` draws otherwise.
    """
    analytic = (
        _analytic_sphere_bare_head(q0sph2, celvol, n_kpts, kind=kind, alpha=alpha)
        if analytic_sphere else 0.0
    )
    per_batch = _minibz_reduce_batches(
        shift_cart, dq_batches, kind=kind, q0sph2=q0sph2, alpha=alpha, zc=zc,
        analytic_sphere=analytic_sphere, adaptive=adaptive, n_coarse=n_coarse,
        eval_batch=lambda _s, _dq, w, _l2, n: float(np.sum(w)) / float(n),
        analytic_term=analytic,
    )
    return float(np.mean(per_batch))


def minibz_moment_tensor(
    shift_cart, dq_batches, *,
    kind: str,
    celvol: float,
    n_kpts: int,
    q0sph2: float,
    alpha: float | None = None,
    zc: float | None = None,
    analytic_sphere: bool = False,
    adaptive: bool = True,
    n_coarse: int = 250_000,
) -> np.ndarray:
    """Mini-BZ Voronoi cell average ``M_ab = <v(q) q_a q_b>_mBZ`` (real ``(3,3)``, bare units).

    Uses the same two BGW branches as :func:`minibz_average` (with isotropic
    Baldereschi sphere term ``δ_ab · (4/9π) q0³ celvol N_k`` for ``bulk_3d``,
    or exact Gaussian-damped radial integral for ``bulk_3d_lr``).
    """
    if analytic_sphere:
        _validate_analytic_sphere_kind(kind, alpha)
        if kind == "bulk_3d_lr":
            a = float(alpha)
            u0 = math.sqrt(float(q0sph2)) / (2.0 * a)
            if u0 < 1.0e-3:
                rad = (float(q0sph2) ** 1.5) / 3.0 * (
                    1.0 - 0.6 * u0 * u0 + (3.0 / 14.0) * (u0 ** 4)
                )
            else:
                rad = 2.0 * (a ** 3) * (
                    math.sqrt(math.pi) * math.erf(u0) - 2.0 * u0 * math.exp(-u0 * u0)
                )
            analytic = (
                np.eye(3) * (4.0 / (3.0 * math.pi)) * rad * float(celvol) * float(n_kpts)
            )
        else:
            analytic = (
                np.eye(3) * (4.0 / (9.0 * math.pi)) * (float(q0sph2) ** 1.5)
                * float(celvol) * float(n_kpts)
            )
    else:
        analytic = np.zeros((3, 3), dtype=np.float64)

    def _eval(shift, dq, w, _len2, n):
        K = shift[None, :] + dq
        return (K * w[:, None]).T @ K / float(n)

    per_batch = _minibz_reduce_batches(
        shift_cart, dq_batches, kind=kind, q0sph2=q0sph2, alpha=alpha, zc=zc,
        analytic_sphere=analytic_sphere, adaptive=adaptive, n_coarse=n_coarse,
        eval_batch=_eval, analytic_term=analytic,
    )
    return np.mean(np.stack(per_batch, axis=0), axis=0)


def minibz_transverse_head_avg(
    shift_cart, dq_batches, *,
    kind: str,
    celvol: float,
    n_kpts: int,
    q0sph2: float,
    alpha: float | None = None,
    zc: float | None = None,
    analytic_sphere: bool = False,
    adaptive: bool = True,
    n_coarse: int = 250_000,
    eps_K2: float = 1e-30,
) -> np.ndarray:
    """Mini-BZ Voronoi cell average ``<v(q) (δ_ab − q̂_a q̂_b)>_mBZ`` (real ``(3,3)``, bare units).

    Uses the same two BGW branches as :func:`minibz_average` (with isotropic
    Baldereschi sphere term ``(2/3) δ_ab · analytic_head``).
    """
    analytic = (
        np.eye(3) * (2.0 / 3.0)
        * _analytic_sphere_bare_head(q0sph2, celvol, n_kpts, kind=kind, alpha=alpha)
        if analytic_sphere else np.zeros((3, 3), dtype=np.float64)
    )

    def _eval(shift, dq, w, len2, n):
        K = shift[None, :] + dq
        t = transverse_projector(K, len2, eps_K2=eps_K2)
        return np.einsum('n,nab->ab', w, t) / float(n)

    per_batch = _minibz_reduce_batches(
        shift_cart, dq_batches, kind=kind, q0sph2=q0sph2, alpha=alpha, zc=zc,
        analytic_sphere=analytic_sphere, adaptive=adaptive, n_coarse=n_coarse,
        eval_batch=_eval, analytic_term=analytic,
    )
    return np.mean(np.stack(per_batch, axis=0), axis=0)


#: Bounded cache for centrosymmetric + holohedry-symmetric body-head mini-BZ draws (host NumPy).
_BODY_DQ_CACHE: "collections.OrderedDict" = collections.OrderedDict()
_BODY_DQ_CACHE_ENTRIES = 4
_HOLOHEDRY_MAX_BOX = 100_000


def _minibz_holohedry_half_ops(
    bvec_np: np.ndarray,
    kgrid: tuple[int, int, int],
    tol: float = 1.0e-6,
) -> np.ndarray:
    """Half-set of Cartesian point-group (holohedry) ops of the mini-BZ lattice ``bvec / kgrid``.

    Returns ``(n_half, 3, 3)`` orthogonal matrices ``O`` such that ``O`` and ``-O``
    together form the complete Bravais point group ``G(B_mini)`` leaving the mini-BZ
    Voronoi cell invariant (e.g., 24 half-ops -> 48 cubic ops, 12 -> 24 hexagonal,
    1 -> 2 inversion-only for triclinic).  Depends purely on ``(bvec, kgrid)`` —
    never on WFN ``ntran`` — so IBZ and ``nosym`` runs receive bit-identical
    point-group-symmetric mini-BZ averages ``f(O K) == f(K)``.
    """
    B = _lll_reduce_3d(
        np.ascontiguousarray(bvec_np, dtype=np.float64)
        / np.asarray([int(s) for s in kgrid], dtype=np.float64)[:, None]
    )
    G = B @ B.T
    try:
        Ginv_diag = np.diag(np.linalg.inv(G))
        Binv = np.linalg.inv(B)
    except np.linalg.LinAlgError:
        return np.eye(3, dtype=np.float64)[None, :, :]
    if not (np.all(np.isfinite(Ginv_diag)) and np.all(Ginv_diag > 0.0)):
        return np.eye(3, dtype=np.float64)[None, :, :]
    norms = np.sqrt(np.maximum(np.diag(G), 0.0))
    cands = []
    for i in range(3):
        rmax = np.ceil(norms[i] * np.sqrt(Ginv_diag) + 1.0e-6).astype(np.int64)
        box_sz = int(np.prod(2 * rmax + 1))
        if box_sz <= 0 or box_sz > _HOLOHEDRY_MAX_BOX:
            return np.eye(3, dtype=np.float64)[None, :, :]
        g0, g1, g2 = np.mgrid[
            -int(rmax[0]):int(rmax[0]) + 1,
            -int(rmax[1]):int(rmax[1]) + 1,
            -int(rmax[2]):int(rmax[2]) + 1,
        ]
        pts = np.column_stack((g0.ravel(), g1.ravel(), g2.ravel()))
        vecs = pts @ B
        n2 = np.einsum("ij,ij->i", vecs, vecs)
        keep = np.abs(n2 - G[i, i]) <= tol * max(1.0, float(G[i, i]))
        cands.append((pts[keep], vecs[keep]))

    p0, v0 = cands[0]
    p1, v1 = cands[1]
    p2, v2 = cands[2]
    tol01 = tol * max(1.0, float(norms[0] * norms[1]))
    tol02 = tol * max(1.0, float(norms[0] * norms[2]))
    tol12 = tol * max(1.0, float(norms[1] * norms[2]))
    ops = []
    for i0 in range(len(p0)):
        for i1 in range(len(p1)):
            if abs(float(np.dot(v0[i0], v1[i1])) - float(G[0, 1])) > tol01:
                continue
            for i2 in range(len(p2)):
                if abs(float(np.dot(v0[i0], v2[i2])) - float(G[0, 2])) > tol02:
                    continue
                if abs(float(np.dot(v1[i1], v2[i2])) - float(G[1, 2])) > tol12:
                    continue
                M = np.vstack((p0[i0], p1[i1], p2[i2]))
                det = int(round(float(np.linalg.det(M))))
                if abs(det) != 1:
                    continue
                O_T = Binv @ (M @ B)
                if np.max(np.abs(O_T @ O_T.T - np.eye(3))) < 1.0e-5:
                    ops.append(O_T.T)
    if not ops:
        return np.eye(3, dtype=np.float64)[None, :, :]
    # Deduplicate (up to sign): pairing with -dq in build_miniBZ_dq_cart restores the full group.
    half_ops = []
    for O in ops:
        if any(np.allclose(O, H, atol=1.0e-5) or np.allclose(O, -H, atol=1.0e-5)
               for H in half_ops):
            continue
        half_ops.append(O)
    return np.ascontiguousarray(np.stack(half_ops, axis=0), dtype=np.float64)


def build_miniBZ_dq_cart(
    kgrid: tuple[int, int, int],
    bvec: np.ndarray,
    *,
    nmc: int = 2**18,
    seed: int = 42,
) -> np.ndarray:
    """POINT-GROUP-SYMMETRIC (holohedry + centrosymmetric) mini-BZ sample, Cartesian.

    Returns ``(2 * n_half, 3)`` offsets δq filling the Voronoi cell of the
    mini-BZ, closed under the complete Bravais point group ``G(B_mini)``
    (which always contains ``-I``): the first ``n_half`` rows are orbit-closed
    under the half-group and the second ``n_half`` rows are their exact
    negations.

    Point-group closure is LOAD-BEARING for both reciprocity and IBZ-vs-``nosym``
    invariance.  The head injected at a slot is ``⟨v(K + δq)⟩``:
    - ``V_q = conj(V_{-q})`` requires ``f(K) = f(-K)`` (0 ULP via ``±δq``).
    - IBZ vs ``nosym`` invariance requires ``f(O K) = f(K)`` for every lattice
      symmetry ``O`` in ``G(B_mini)``; without holohedry closure, an unsymmetrized
      MC draw introduces ``~0.15%`` directional variance across cubic-equivalent
      ``q``-vectors in ``nosym`` runs, splitting degenerate bands and amplifying
      across QSGW maps.  Because ``G(B_mini)`` is derived purely from ``(bvec,
      kgrid)`` (independent of WFN ``ntran``), IBZ and ``nosym`` receive
      bit-identical point-group-symmetric mini-BZ averages at the same sample count.

    Row convention: ``bvec`` rows are the Cartesian reciprocal vectors, so
    the draw goes through :func:`minibz_frac_to_cart` (``U @ bvec``) with
    ``nmax = 3`` Voronoi folding.
    """
    bvec_np = np.ascontiguousarray(bvec, dtype=np.float64)
    nkx, nky, nkz = (int(s) for s in kgrid)
    key = (nkx, nky, nkz, bvec_np.tobytes(), int(nmc), int(seed))
    cached = _BODY_DQ_CACHE.get(key)
    if cached is not None:
        _BODY_DQ_CACHE.move_to_end(key)
        return cached.copy()
    half_ops = _minibz_holohedry_half_ops(bvec_np, (nkx, nky, nkz))
    n_ops = int(half_ops.shape[0])
    n_base = max(1, (int(nmc) + n_ops - 1) // n_ops)
    rng = np.random.RandomState(seed)
    randvals = rng.uniform(0, 1, (n_base, 3))
    b_mini = bvec_np / np.asarray([nkx, nky, nkz], dtype=np.float64)[:, None]
    b_wrap = _lll_reduce_3d(b_mini)
    dq_base = _wrap_unit_box_to_minibz_np(
        randvals, b_wrap, np.eye(3, dtype=np.float64), nmax=3, is_2d=False)
    dq = np.ascontiguousarray(
        np.einsum("gij,nj->gni", half_ops, dq_base).reshape(-1, 3),
        dtype=np.float64,
    )
    out = np.concatenate([dq, -dq], axis=0)
    out.setflags(write=False)
    _BODY_DQ_CACHE[key] = out
    while len(_BODY_DQ_CACHE) > _BODY_DQ_CACHE_ENTRIES:
        _BODY_DQ_CACHE.popitem(last=False)
    return out.copy()


def build_v_head_miniBZ_fn_3d(
    kgrid: tuple[int, int, int],
    bvec: np.ndarray,
    cell_volume: float,
    *,
    nmc: int = 2**18,
    seed: int = 42,
):
    """Mini-BZ-averaged Coulomb head as a FUNCTION of Cartesian ``q+G``.

    3D bulk only.  Returns ``head_fn(K_cart) -> (m,) float64``, where
    ``K_cart`` is ``(m, 3)`` Cartesian ``q+G`` and the value is
    ``⟨8π/|K + δq|²⟩_miniBZ / Ω_cell`` in Rydberg.  This is the
    ``v_head_fn`` argument of :func:`~vcoul.base.v_qG_table`, which
    evaluates it at every slot attaining ``argmin |q+G|²`` — see that
    function's HEAD SLOT note for why the selection is by argmin and why
    ALL of the argmin.

    This REPLACES ``build_v_head_miniBZ_avg_3d``, which returned an
    ``(nkx, nky, nkz)`` table indexed by the BGW-wrapped q index.  That
    shape was unfixable rather than merely inconvenient: a per-q value is
    attached to ``q_frac @ bvec``, which is NOT the argmin ``q+G`` on 12
    of Si's 64 q, and it carries no per-slot resolution at all — the
    caller must evaluate the head at each tied slot's own K before it can
    average over the tied set.

    ``f(K) = f(−K)`` holds to machine precision here because
    :func:`build_miniBZ_dq_cart` is centrosymmetric; Γ is not
    special-cased (the caller skips it — the q→0 head is the separate
    rank-1 Σ_X term).

    ``bvec`` is taken RAW rather than as a
    :class:`~vcoul.geometry.CoulombGeometry` because the one production
    caller has ``(kgrid, bvec, cell_volume)`` in hand and no wfn, and
    because the frozen-reference pins (seed=42, nmc=2**18) are pins on
    THIS signature.
    """
    dq_cart = build_miniBZ_dq_cart(kgrid, bvec, nmc=nmc, seed=seed)
    n_half = int(dq_cart.shape[0]) // 2
    dq_half = np.ascontiguousarray(dq_cart[:n_half], dtype=np.float64)
    dq2 = np.ascontiguousarray(np.einsum("ij,ij->i", dq_half, dq_half), dtype=np.float64)
    safe_k2 = (float(np.sqrt(np.max(dq2))) + 1.0e-10) ** 2 if n_half > 0 else 0.0
    inv_n_fact = 1.0 / (float(dq_cart.shape[0]) * float(cell_volume))
    c8pi = 8.0 * np.pi
    c16pi_inv = (16.0 * np.pi) * inv_n_fact

    def head_fn(K_cart) -> np.ndarray:
        K = np.asarray(K_cart, dtype=np.float64).reshape(-1, 3)
        m = int(K.shape[0])
        if m == 0:
            return np.empty((0,), dtype=np.float64)
        k2 = np.einsum("ij,ij->i", K, K)
        KT = np.ascontiguousarray(K.T, dtype=np.float64)
        acc = np.zeros(m, dtype=np.float64)
        all_safe = bool(np.all(k2 > safe_k2))
        blk = max(1024, min(32768, 131072 // max(m, 1)))
        if all_safe:
            for s in range(0, n_half, blk):
                e = min(s + blk, n_half)
                dot2 = dq_half[s:e] @ KT
                dot2 *= 2.0
                dot2 *= dot2                        # (2*dq.K)^2, strictly even in K
                base = dq2[s:e, None] + k2[None, :]
                denom = base * base
                denom -= dot2
                np.divide(base, denom, out=denom)
                acc += np.sum(denom, axis=0)
            return acc * c16pi_inv
        for s in range(0, n_half, blk):
            e = min(s + blk, n_half)
            dot2 = 2.0 * (dq_half[s:e] @ KT)
            base = dq2[s:e, None] + k2[None, :]
            lp = base + dot2
            lm = base - dot2
            vp = np.where(lp < 1.0e-24, 0.0, c8pi / np.where(lp < 1.0e-24, 1.0, lp))
            vm = np.where(lm < 1.0e-24, 0.0, c8pi / np.where(lm < 1.0e-24, 1.0, lm))
            acc += np.sum(vp + vm, axis=0)
        return acc * inv_n_fact

    return head_fn
