"""Sketched whole-orbit QRCP pruning of over-sampled ISDF candidate points.

The prune keeps the candidates that add the most independent directions to
the q=0 pair Gram of the candidate pool,

    G[a,a'] = sum_k w_k sum_{l in L, b in B} conj(rho_lbk(a)) rho_lbk(a'),
    rho_lbk(a) = sum_s conj(psi_lks(a)) psi_bks(a),

i.e. QRCP on the pair matrix ``Z`` (rows ``(k,l,b)``, columns the
candidates) restricted to the pool, without ever forming ``G``: it works on
the Khatri-Rao structured Gaussian sketch ``Y = Omega Z`` of ``r'`` rows,

    Y_j(a) = r'^(-1/2) sum_k sqrt(w_k) sum_s (sum_l g^L_jkl conj psi_lks(a))
                                             (sum_b g^B_jkb psi_bks(a)),

with ``g ~ CN(0,1)`` drawn per k row and sketch row from
``jax.random.fold_in`` (the same numbers on every rank and mesh, never stored
beyond one k), so ``E[Y^H Y] = G`` with the Gram's conjugation, k weights and
band norms.  The current channel (``gamma_mode='transverse'``, bispinors)
sketches the stacked-current Gram ``sum_i Z_i^H Z_i`` of
``Z_i(a) = <psi^L(a)|alpha^i|psi^B(a)>``, one independent draw per
component (:func:`sketch_vertices`).

The selection is orbit-blocked near-greedy QRCP on ``Y``
(``docs/theory/centroid-selection.md``; Lu & Ying's randomized ISDF point
selection).  Per block:

1. orbits are scored by the mean residual of their members;
2. the top ``b`` orbits' columns ``C`` are gathered as row slabs of the
   flattened mesh and their block Gram ``H = C^H C`` is formed
   (``distrib_la.replicated_gram``, rank-ordered);
3. orbits are admitted in order while their in-block score stays above
   ``gamma`` times the block's leading score and they fit the point budget,
   each member pivoted by pivoted Cholesky on ``H`` (largest residual first);
4. the admitted directions are orthonormalized by CholQR2 on the row slabs
   (its Gram again ``distrib_la.replicated_gram``) and every column is
   deflated once, ``Y <- Y - Q (Q^H Y)``, in place with ``Y`` donated
   (``distrib_la.project_out``: each rank's columns in one-tile panels).

Residuals are read through the sketch's shrinkage: after ``t`` orthonormal
directions are removed, a Gaussian sketch keeps on average the fraction
``(r' - t)/r'`` of a column's true residual (``E ||(1 - Q Q^H) Omega z||^2
= (r' - t)/r' ||z_perp||^2``; measured for this sketch in the selection
audit).  Every comparison with the floor and every reported residual uses
the shrink-corrected ``d_hat = d r'/(r' - t)``, unbiased for a column the
selection did not condition on (the columns a select leaves behind keep the
selection's own downward bias, ~15-20% at ``r' - t = 64``).

One deflation pass suffices: the pivots read column norms, whose rounding
stays at ``O(eps n_blocks ||y||)`` per column whatever the drift of the
discarded basis' mutual orthogonality; the block's own basis is orthonormal
to working precision (CholQR2 below ``kappa = eps^(-1/2)``, which the floor
``sqrt(eps) max d0`` guarantees).

Memory: ``16 r' M/P`` for the sketch, the k batch's WFN face on the same
flattened-mesh candidate layout, a fixed-tile block (``16 r' m_b`` gather
buffer, ``16 r' m_b/P`` slabs), a replicated block basis ``16 r' m_b``, and
one column panel of at most a fixed tile while the deflation and the column
norms stream each rank's block (never a second copy of the sketch).

Shapes and shardings (``CAND`` is the flattened mesh, y-major):

    psi         (nk, nb, ns, M_pad)  P(None, None, None, CAND)  loader face
    Y           (1, R, M_pad)        P(None, None, CAND)        the sketch
    d, active   (M_pad,)             P(CAND)                    ||Y[:, a]||^2
    C slabs     (R, m_b)             P(CAND, None)              one block
    H, L        (m_b, m_b), (m_b, t) replicated                 block Gram, factor
    Q           (R, t)               replicated                 block basis

``R`` is ``r'`` padded to a multiple of ``P`` with zero rows; ``t`` is the
block's column count padded to the deflation chunk.
"""

from __future__ import annotations

import math
import resource
import time
from dataclasses import replace
from functools import lru_cache, partial

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax, shard_map
from jax.experimental import multihost_utils as _mh
from jax.scipy.linalg import solve_triangular
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from ffi import _services      # noqa: F401  (path bootstrap; see candidates)

_services.ensure_on_path()
import lxkit

import distrib_la                                               # noqa: E402
from lxkit import ordered_psum                                  # noqa: E402

from common import timing                                       # noqa: E402
from common.collectives import device_put_process_local         # noqa: E402
from common.log import get_logger                               # noqa: E402

from . import distribution as dist                              # noqa: E402
from .candidates import (                                       # noqa: E402
    candidate_band_carrier,
    candidate_k_schedule,
    candidate_star_wedge_plan,
    check_pair_space_window,
    emit_complete_groups,
    left_band_slice,
    load_candidate_faces,
    refuse_unless_select_certified,
    unpicked_over_floor,
)

log = get_logger(__name__)

#: The candidate axis: every rank, y-major.  The loader's ``faces='cand'``
#: face and the sketch share it, so the sketch is built with no exchange.
CAND = ("y", "x")

#: Default acceptance cut: an orbit enters a block while its in-block mean
#: residual is at least ``gamma`` times the block's leading score.
GAMMA_DEFAULT = 0.7

_C128 = 16


def _gram_block_cap() -> int:
    """Byte-driven upper bound on block columns so the ``(m_b, m_b)`` Gram fits a tile."""
    from runtime.tiles import TILE_BYTES
    return max(1, int(math.isqrt(max(1, int(TILE_BYTES) // (4 * _C128)))))


#: Default sketch block width in candidate columns (byte-driven from ``TILE_BYTES``).
BLOCK_COLUMNS = _gram_block_cap()


def _deflate_chunk(n_rows_pad: int, m_b: int) -> int:
    """Byte-driven deflation chunk width in ``[1, max(1, m_b)]`` (zero hardcoded tiles)."""
    from runtime.tiles import tile_units
    cap = max(1, int(m_b))
    per_col = max(1, 8 * _C128 * max(1, int(n_rows_pad)))
    return max(1, min(cap, int(tile_units(per_col, cap))))


def _cholesky_panel_width(m_b: int, s_max: int) -> int:
    """Byte-driven panel width ``b_chol`` for tiled BLAS-3 pivoted Cholesky on ``H``."""
    from runtime.tiles import tile_units
    cap = max(1, min(int(m_b), max(int(s_max), int(math.isqrt(max(1, int(m_b)))))))
    per_col = max(1, 2 * _C128 * max(1, int(m_b)))
    return max(1, min(cap, int(tile_units(per_col, cap))))


def sketch_rows_default(n_points: int) -> int:
    """``r' = N + max(64, ceil(0.1 N))`` sketch rows for a budget of ``N`` points."""
    n = int(n_points)
    return n + max(64, int(math.ceil(0.1 * n)))


def sketch_row_carrier(n_rows: int, mesh: Mesh) -> int:
    """``R``: ``r'`` rounded up to the mesh size (the block slabs split rows over it)."""
    p = int(mesh.size)
    return -(-int(n_rows) // p) * p


def sketch_block_columns(n_rows_pad: int, *, room_bytes: float | int | None = None) -> int:
    """Block columns ``m_b``: byte-driven cap from ``runtime.tiles`` or live ``room_bytes``.

    When ``room_bytes`` is supplied and positive, scales the block budget across
    ``clamp(0.15 * room_bytes, min(TILE_BYTES, 0.15 * room_bytes), 4 GiB) // (16 * R)``
    (clamped by ``_gram_block_cap()``), never clamping tight ``room_bytes`` UP to 1 GiB;
    keeps 1 GiB ``TILE_BYTES`` default when ``room_bytes is None`` for backward compat.
    """
    from runtime.tiles import TILE_BYTES, tile_units
    cap = _gram_block_cap()
    per_col = max(1, _C128 * max(1, int(n_rows_pad)))
    if room_bytes is not None and math.isfinite(float(room_bytes)) and float(room_bytes) > 0.0:
        lo_b = min(int(TILE_BYTES), max(1, int(0.15 * float(room_bytes))))
        hi_b = max(lo_b, 4 * (1 << 30))
        budget_b = min(hi_b, max(lo_b, int(0.15 * float(room_bytes))))
        return max(1, min(cap, int(budget_b // per_col)))
    return int(tile_units(per_col, cap))


def sketch_block_default(
    largest_orbit: int, n_rows_pad: int | None = None, *, room_bytes: float | int | None = None,
) -> int:
    """Orbits per block: ``max(1, m_b // |O|max)`` with ``m_b`` from :func:`sketch_block_columns`."""
    cols = (
        _gram_block_cap()
        if n_rows_pad is None
        else sketch_block_columns(n_rows_pad, room_bytes=room_bytes)
    )
    return max(1, int(cols) // max(1, int(largest_orbit)))


def _basis_width(m_b: int, chunk: int | None = None,
                 n_rows_pad: int | None = None) -> int:
    """The block basis carrier: ``m_b`` floored to a multiple of ``chunk`` when ``m_b >= chunk``."""
    m_i = max(1, int(m_b))
    ch = max(1, int(chunk) if chunk is not None
             else _deflate_chunk(1 if n_rows_pad is None else int(n_rows_pad), m_i))
    if m_i >= ch:
        return (m_i // ch) * ch
    return ch


# ═══════════════════════════════════════════════════════════════════════
# Programs (geometry-only caches: no data, WFN or mesh payload retained)
# ═══════════════════════════════════════════════════════════════════════

_EXECUTABLES: dict = {}


def _admitted(kernel, args, stage: str, mesh: Mesh, *, face: bool,
              room_bytes: int | None = None):
    """Compile ``kernel`` at ``args`` once, admit its new bytes, book them.

    The price is the program that runs, compiled at its operands
    (``runtime.aot_memory.compiled_price``: temporaries plus outputs less
    aliases, the largest any rank reads), as an increment beside the bytes
    already live; ``lxkit.memory.admit`` warns and runs when it is over the
    room.  ``face`` says the figure falls with the mesh (sharded outputs).
    """
    from common.gpu_utils import device_budget_bytes
    from lxkit import memory
    from runtime.aot_memory import compiled_price
    key = (kernel, tuple((tuple(a.shape), str(a.dtype), getattr(a, "sharding", None))
                         for a in jax.tree.leaves(args)))
    if key not in _EXECUTABLES:
        _EXECUTABLES[key] = kernel.lower(*args).compile()
        compiled = _EXECUTABLES[key]
        device_budget_bytes()
        price = replace(compiled_price(compiled=compiled, ranks=int(mesh.size),
                                       face=face, source=stage), increment=True)
        admit_room = int(room_bytes) if room_bytes is not None else memory.room(bucketed=False)
        memory.admit(stage, price, admit_room)
        memory.book(price)
    return _EXECUTABLES[key]


@lru_cache(maxsize=None)
def _zero_kernel(mesh: Mesh, n_rows_pad: int, m_pad: int):
    """The ``(1, R, M_pad)`` zero sketch at ``P(None, None, CAND)``."""
    out = NamedSharding(mesh, P(None, None, CAND))

    @jax.jit(out_shardings=out)
    def zero():
        return jnp.zeros((1, int(n_rows_pad), int(m_pad)), dtype=jnp.complex128)

    return zero


def _factor_rows(key, rows, n: int, factors: str, *, k_pos=None, which=0,
                 n_left=1, n_right=1, n_rows=1, vertex=0, n_k=1):
    """Sketch factor rows ``g[j, :]`` (``(len(rows), n)`` complex128, replicated).

    ``factors='gaussian'``: row ``j`` is ``CN(0,1)`` from ``fold_in(key, j)``,
    so a row's numbers do not depend on the tiling or the mesh.
    ``factors='exhaustive'``: ``Omega`` is the identity on the pair index
    ``j = ((v N_k + k) n_L + l) n_B + b`` (``r' = n_v N_k n_L n_B``, one block
    of rows per vertex ``v``), scaled by ``r'^(1/4)`` so ``Y^H Y`` is the
    Gram exactly -- the exactness check of the construction.
    """
    if factors == "gaussian":
        return jax.vmap(lambda j: jax.random.normal(
            jax.random.fold_in(key, j), (int(n),), dtype=jnp.complex128))(rows)
    pair = rows - vertex * (n_k * n_left * n_right)
    k_of = pair // (n_left * n_right)
    sel = (pair // n_right) % n_left if which == 0 else pair % n_right
    own = (pair >= 0) & (k_of == k_pos)
    hit = own[:, None] & (sel[:, None] == jnp.arange(int(n))[None, :])
    return hit.astype(jnp.complex128) * (float(n_rows) ** 0.25)


#: The q = 0 feature channels the sketch can carry: the charge pair density
#: (vertex 1) and the three stacked Dirac currents ``alpha^i``, i = 1, 2, 3
#: (``--density-mode current``).
GAMMA_MODES = ("charge", "transverse")


def sketch_vertices(gamma_mode: str) -> tuple:
    """The channel's spin vertices as static ``((perm, phase), ...)`` host tuples.

    ``vertex[a, b] = phase[a] delta_{b, perm[a]}`` (``common.gamma_matrices``).
    ``charge``: the identity (2 or 4 components; ``perm=None``).
    ``transverse``: ``alpha^1, alpha^2, alpha^3`` on four-component bispinors,
    each sketched with its own Gaussian factors so ``E[Y^H Y] = sum_i Z_i^H Z_i``,
    ``Z_i(a) = <psi^L(a)| alpha^i |psi^B(a)>``: the stacked-current Gram the
    current ζ channels fit.
    """
    mode = str(gamma_mode).strip().lower()
    if mode == "charge":
        return ((None, None),)
    if mode == "transverse":
        from common.gamma_matrices import gamma_perm_phase_host
        out = []
        for mu in (1, 2, 3):
            perm, phase = gamma_perm_phase_host(mu)
            out.append((tuple(int(p) for p in perm),
                        tuple(complex(c) for c in phase)))
        return tuple(out)
    raise ValueError(f"gamma_mode must be one of {GAMMA_MODES}; got {gamma_mode!r}")


@lru_cache(maxsize=None)
def _sketch_kernel(mesh: Mesh, nb_r: int, ns: int, m_pad: int, n_rows_pad: int,
                   n_rows: int, width: int, left: tuple | None, nb_l: int,
                   factors: str, vertices: tuple = ((None, None),), n_k: int = 1):
    """One k batch's Khatri-Rao accumulation ``Y += Omega_k Z_k`` (Y donated).

    Operands: ``Y (1, R, M_pad)`` at ``P(None,None,CAND)``; right face
    ``(nk, nb_r, ns, M_pad)`` and, unless ``left = (lo, hi)`` names it inside
    the right one, the left face ``(nk, nb_l, ns, M_pad)``, both at
    ``P(None,None,None,CAND)`` (the loader's ``faces='cand'``: every rank
    holds its own candidate columns, every band); replicated
    ``sqrt_w (nk,)``, ``k_ids (nk,)`` (full-BZ rows, the PRNG stream),
    ``k_pos (nk,)`` (positions in the selected-row order), the key data and
    the row-tile ``starts`` / ``valid_from`` ``(n_tiles,)``.  Per k and row
    tile and vertex ``(perm, phase)`` the two factor GEMMs
    ``(ns, t, nb) x (ns, nb, M_pad)`` run through ``distrib_la``'s planned
    local GEMM on the candidate columns, and
    ``sum_a phase[a] (g^L conj psi)[a] (g^B psi)[perm[a]]`` is added into
    ``Y``'s rows (the identity vertex: the spin sum of the Hadamard product).
    Each vertex draws its own factors (``fold_in(key_k, 2v)``, ``2v + 1``;
    vertex 0 keeps the charge streams).  ``n_k`` is the total k count of the
    exhaustive check's row blocks.  Rows below ``valid_from`` (the clamped
    last tile's overlap) add nothing; rows ``>= r'`` of the carrier are
    never written.
    """
    cand = NamedSharding(mesh, P(None, None, CAND))
    plan_l = distrib_la.local_gemm_plan(
        mesh, m=width, k=nb_l, n=m_pad, nq=ns, dtype=jnp.complex128,
        out_spec=P(None, None, CAND), warmup=False)
    plan_r = distrib_la.local_gemm_plan(
        mesh, m=width, k=nb_r, n=m_pad, nq=ns, dtype=jnp.complex128,
        out_spec=P(None, None, CAND), warmup=False)
    scale = 1.0 / math.sqrt(float(n_rows))
    nested = left is not None

    def build(Y, psi_r, psi_l, sqrt_w, k_ids, k_pos, key_data, starts, valid_from):
        key = jax.random.wrap_key_data(key_data)

        def one_k(Y, xs):
            face_r, face_l, w_k, k_id, kp = xs
            B_op = jnp.transpose(face_r, (1, 0, 2))           # (ns, nb_r, M)
            A_op = (B_op[:, left[0]:left[1], :] if nested
                    else jnp.transpose(face_l, (1, 0, 2)))    # (ns, nb_l, M)
            key_k = jax.random.fold_in(key, k_id)

            def one_tile(Y, tile):
                start, first_new = tile
                rows = start + jnp.arange(width, dtype=jnp.int32)
                contrib = jnp.zeros((width, int(m_pad)), jnp.complex128)
                for v, (perm, phase) in enumerate(vertices):
                    key_l = jax.random.fold_in(key_k, 2 * v)
                    key_b = jax.random.fold_in(key_k, 2 * v + 1)
                    kw = dict(k_pos=kp, n_left=nb_l, n_right=nb_r, n_rows=n_rows,
                              vertex=v, n_k=n_k)
                    g_l = _factor_rows(key_l, rows, nb_l, factors, which=0, **kw)
                    g_b = _factor_rows(key_b, rows, nb_r, factors, which=1, **kw)
                    # sum_l g^L conj(psi_l) = conj(sum_l conj(g^L) psi_l)
                    a_l = jnp.conj(plan_l(jnp.broadcast_to(
                        jnp.conj(g_l)[None], (ns, width, nb_l)), A_op))
                    a_b = plan_r(jnp.broadcast_to(g_b[None], (ns, width, nb_r)), B_op)
                    if perm is None:
                        contrib = contrib + jnp.sum(a_l * a_b, axis=0)
                    else:
                        ph = jnp.asarray(phase, jnp.complex128)[:, None, None]
                        contrib = contrib + jnp.sum(
                            ph * a_l * a_b[jnp.asarray(perm, jnp.int32)], axis=0)
                contrib = (w_k * scale) * contrib
                contrib = jnp.where((rows >= first_new)[:, None], contrib,
                                    jnp.zeros((), contrib.dtype))
                zero = jnp.int32(0)
                cur = lax.dynamic_slice(Y, (zero, start, zero), (1, width, int(m_pad)))
                return lax.dynamic_update_slice(
                    Y, cur + contrib[None], (zero, start, zero)), None

            Y, _ = lax.scan(one_tile, Y, (starts, valid_from), unroll=1)
            return Y, None

        xs = (psi_r, psi_r if nested else psi_l, sqrt_w, k_ids, k_pos)
        Y, _ = lax.scan(one_k, Y, xs, unroll=1)
        return jax.lax.with_sharding_constraint(Y, cand)

    return jax.jit(build, donate_argnums=(0,), out_shardings=cand)


def sketch_from_faces(Y, psi_r, psi_l, mesh: Mesh, *, n_rows: int, sqrt_w,
                      k_ids, k_pos, key_data, left_slice,
                      factors: str = "gaussian", gamma_mode: str = "charge",
                      n_k: int | None = None,
                      room_bytes: int | None = None):
    """Add one k batch's sketch rows to ``Y`` (donated) from its WFN faces.

    Implements ``Y_j(a) += r'^(-1/2) sum_k sqrt(w_k) sum_v sum_s
    phase_v[s] (g^L_v conj psi)[s] (g^B_v psi)[perm_v[s]]`` over the
    channel's vertices (:func:`sketch_vertices`; the charge channel is one
    identity vertex) for the batch's k rows.

    Parameters
    ----------
    Y : (1, R, M_pad) complex128, ``P(None, None, CAND)``
        The running sketch (``R >= r'``; rows ``>= r'`` stay zero); donated.
    psi_r : (nk, nb_r, ns, M_pad) complex128, ``P(None, None, None, CAND)``
        Right-window face (the loader's ``faces='cand'``).
    psi_l : (nk, nb_l, ns, M_pad) or None
        Left-window face; ``None`` when ``left_slice = (lo, hi)`` names it as
        the right face's band rows.
    n_rows : int
        ``r'``, the sketch rows (the scale ``r'^(-1/2)``).
    sqrt_w, k_ids, k_pos : (nk,) host arrays
        ``sqrt(w_k)`` (full-zone normalization), full-BZ row ids (the PRNG
        stream) and positions in the selected-row order.
    key_data : (2,) uint32 host array
        ``jax.random.key_data`` of the run's key.
    factors : {'gaussian', 'exhaustive'}
        ``'exhaustive'`` is the identity sketch of the exactness check.
    gamma_mode : {'charge', 'transverse'}
        The feature channel; ``'transverse'`` needs four-component faces.
    n_k : int or None
        Total k rows of the exhaustive check's row blocks (``None``: this
        batch's).

    Returns
    -------
    Y : the updated sketch, same shape and sharding.
    """
    from runtime.tiles import tile_plan
    _, n_rows_pad, m_pad = (int(v) for v in Y.shape)
    nk, nb_r, ns, _ = (int(v) for v in psi_r.shape)
    vertices = sketch_vertices(gamma_mode)
    if vertices[0][0] is not None and ns != 4:
        raise ValueError(f"the transverse sketch needs four-component faces; got ns={ns}")
    if left_slice is not None:
        left = (int(left_slice[0]), int(left_slice[1]))
        nb_l = left[1] - left[0]
    else:
        left, nb_l = None, int(psi_l.shape[1])
    if m_pad % int(mesh.size):
        raise ValueError(f"sketch candidate carrier {m_pad} does not tile {mesh.size} ranks")
    if not 0 < int(n_rows) <= n_rows_pad:
        raise ValueError(f"sketch rows {n_rows} exceed the row carrier {n_rows_pad}")
    m_loc = m_pad // int(mesh.size)
    # Row tile from the shapes alone (fixed tile): the two factor products,
    # their Hadamard sum and the factor rows of one tile.
    per_row = _C128 * ((2 * ns + 1) * m_loc + (1 + ns) * (nb_l + nb_r))
    width, starts = tile_plan(per_row, int(n_rows))
    valid_from = np.asarray([j * width for j in range(len(starts))], dtype=np.int32)
    rep = NamedSharding(mesh, P())
    put = lambda a, dt: device_put_process_local(np.asarray(a, dtype=dt), rep)  # noqa: E731
    kernel = _sketch_kernel(mesh, nb_r, ns, m_pad, n_rows_pad, int(n_rows),
                            int(width), left, nb_l, str(factors), vertices,
                            int(nk if n_k is None else n_k))
    args = (Y, psi_r, psi_l, put(sqrt_w, np.float64), put(k_ids, np.int32),
            put(k_pos, np.int32), put(key_data, np.uint32),
            put(starts, np.int32), put(valid_from, np.int32))
    exe = _admitted(kernel, args, "kmeans candidate sketch build (one k batch)",
                    mesh, face=True, room_bytes=room_bytes)
    return exe(*args)


def _qpsk_rows(key_k, rows):
    """Circularly symmetric 4-phase Rademacher ``{+1, -1, +i, -i}`` per global row ``j``.

    Satisfies ``|xi|^2 == 1`` deterministically (zero modulus variance),
    ``E[xi] = 0``, and ``E[xi^2] = 0`` (halving cross-term variance vs real
    ``+-1``).  Drawn via ``fold_in(key_k, j)`` so values are independent of
    device mesh, row tiling, and parent batching.
    """
    table = jnp.asarray((1.0 + 0.0j, -1.0 + 0.0j, 0.0 + 1.0j, 0.0 - 1.0j),
                        dtype=jnp.complex128)
    return jax.vmap(lambda j: table[jax.random.randint(
        jax.random.fold_in(key_k, j), (), 0, 4)])(rows)


def _star_row_tile_plan(per_row: float, n_rows: int, n_rows_pad: int,
                        mesh: Mesh, is_identity_perm: bool):
    """Fixed-tile row windows ``(width, starts, valid_from)`` for star-wedge sketching.

    When cross-rank candidate permutation is active (``not is_identity_perm``
    and ``mesh.size > 1``), ``width`` is a positive multiple of ``mesh.size``
    within ``n_rows_pad`` so ``all_to_all`` splits rows evenly with zero pad
    waste while rows ``>= n_rows`` stay masked to exact zero.
    """
    from runtime.tiles import tile_plan, tile_units
    p = int(mesh.size)
    if is_identity_perm or p == 1:
        width, starts = tile_plan(per_row, int(n_rows))
        valid_from = np.asarray([j * width for j in range(len(starts))], dtype=np.int32)
        return int(width), np.asarray(starts, dtype=np.int32), valid_from
    raw = int(tile_units(per_row, int(n_rows_pad)))
    if raw >= p:
        width = min(int(n_rows_pad), (raw // p) * p)
    else:
        # Avoid forcing width = P (e.g. 576) when raw < P causes O(P) HBM blowup;
        # align to px = mesh.shape['x'] (or isqrt(P)) and pad inside _star_mix's all_to_all.
        _mshape = getattr(mesh, "shape", None)
        px = (
            max(1, int(_mshape["x"]))
            if (_mshape is not None and "x" in _mshape)
            else max(1, math.isqrt(p))
        )
        align = max(1, min(px, int(n_rows_pad)))
        width = min(int(n_rows_pad), max(align, (raw // align) * align))
    n_tiles = -(-int(n_rows) // width)
    starts = np.asarray([min(j * width, int(n_rows_pad) - width)
                         for j in range(n_tiles)], dtype=np.int32)
    valid_from = np.asarray([j * width for j in range(n_tiles)], dtype=np.int32)
    return int(width), starts, valid_from


@lru_cache(maxsize=None)
def _sketch_star_kernel(mesh: Mesh, nb_r: int, ns: int, m_pad: int, n_rows_pad: int,
                        n_rows: int, width: int, left: tuple | None, nb_l: int,
                        factors: str, vertices: tuple = ((None, None),),
                        is_identity_perm: bool = False, n_k: int = 1):
    """One star-wedge parent batch's ``q=0`` sketch accumulation (Y donated).

    Runs the two band-factor GEMMs ONCE per star parent ``p``, then expands the
    parent's sketch across every member ``k in star(p)`` via candidate
    permutation ``sym_perm`` and antiunitary conjugation ``is_trs`` with
    independent circularly symmetric QPSK mixing (``factors='gaussian'``) or
    exact per-``k`` row placement (``factors='exhaustive'``).  Cross-rank
    permutations use a volume-preserving ``all_to_all`` on the active row tile
    (``width // P x M_pad == width x M_loc`` per rank — zero ``O(P)``
    replication and zero collectives inside the star loop).
    """
    cand = NamedSharding(mesh, P(None, None, CAND))
    p_size = int(mesh.size)
    m_loc = int(m_pad) // p_size
    nested = left is not None

    if factors == "exhaustive":
        n_pair = int(nb_l) * int(nb_r)
        need_a2a = (not is_identity_perm) and (p_size > 1)
        pair_pad = -(-n_pair // p_size) * p_size if need_a2a else n_pair

        def _exh_shard(Y, psi_r, psi_l, sym_perm, star_len, star_slot,
                       star_trs, star_sw, star_kpos):
            def one_parent(Y, xs):
                face_r, face_l, s_len, s_slot, s_trs, s_sw, s_kpos = xs
                fl = face_r[left[0]:left[1]] if nested else face_l
                for v, (perm_v, phase_v) in enumerate(vertices):
                    if perm_v is None:
                        z_pv = jnp.einsum("lsm,bsm->lbm", jnp.conj(fl), face_r)
                    else:
                        ph = jnp.asarray(phase_v, jnp.complex128)[None, :, None]
                        z_pv = jnp.einsum(
                            "lsm,bsm->lbm", ph * jnp.conj(fl),
                            face_r[:, jnp.asarray(perm_v, jnp.int32), :])
                    z_pv = z_pv.reshape(n_pair, m_loc)
                    if need_a2a:
                        z_pad = (jnp.pad(z_pv, ((0, pair_pad - n_pair), (0, 0)))
                                 if pair_pad > n_pair else z_pv)
                        z_slab = lxkit.all_to_all(
                            z_pad, CAND, split_axis=0, concat_axis=1, tiled=True)
                    else:
                        z_slab = z_pv

                    v_base = jnp.int32(v * int(n_k))

                    def one_member(m_i, Y_cur):
                        if is_identity_perm:
                            img_slab = z_slab
                        else:
                            img_slab = jnp.take(
                                z_slab, sym_perm[s_slot[m_i]], axis=1,
                                mode="clip")
                        img_slab = jnp.where(
                            s_trs[m_i], jnp.conj(img_slab), img_slab)
                        img_slab = s_sw[m_i] * img_slab
                        if need_a2a:
                            img = lxkit.all_to_all(
                                img_slab, CAND, split_axis=1, concat_axis=0,
                                tiled=True)[:n_pair]
                        else:
                            img = img_slab
                        row0 = (v_base + s_kpos[m_i]) * jnp.int32(n_pair)
                        return lax.dynamic_update_slice(
                            Y_cur, img[None], (jnp.int32(0), row0, jnp.int32(0)))

                    Y = lax.fori_loop(jnp.int32(0), s_len, one_member, Y)
                return Y, None

            xs = (psi_r, psi_r if nested else psi_l, star_len, star_slot,
                  star_trs, star_sw, star_kpos)
            Y, _ = lax.scan(one_parent, Y, xs, unroll=1)
            return Y

        in_specs = (P(None, None, CAND), P(None, None, None, CAND),
                    P(None, None, None, CAND), P(), P(), P(), P(), P(), P())
        exh_sm = shard_map(_exh_shard, mesh=mesh, in_specs=in_specs,
                           out_specs=P(None, None, CAND), check_vma=False)

        def build_exh(Y, psi_r, psi_l, sym_perm, parent_ids, star_len,
                      star_slot, star_trs, star_sw, star_kids, star_kpos,
                      key_data, starts, valid_from):
            del parent_ids, star_kids, key_data, starts, valid_from
            return exh_sm(Y, psi_r, psi_r if nested else psi_l, sym_perm,
                          star_len, star_slot, star_trs, star_sw, star_kpos)

        return jax.jit(build_exh, donate_argnums=(0,), out_shardings=cand)

    # Gaussian star-wedge kernel: 2 band GEMMs per parent + volume-preserving
    # star permutation and QPSK mixing.
    plan_l = distrib_la.local_gemm_plan(
        mesh, m=width, k=nb_l, n=m_pad, nq=ns, dtype=jnp.complex128,
        out_spec=P(None, None, CAND), warmup=False)
    plan_r = distrib_la.local_gemm_plan(
        mesh, m=width, k=nb_r, n=m_pad, nq=ns, dtype=jnp.complex128,
        out_spec=P(None, None, CAND), warmup=False)
    scale = 1.0 / math.sqrt(float(n_rows))
    need_a2a = (not is_identity_perm) and (p_size > 1)
    width_pad = -(-int(width) // p_size) * p_size if need_a2a else int(width)
    width_loc = width_pad // p_size if need_a2a else int(width)

    def _star_mix(u_p, sym_perm, s_len, s_slot, s_trs, s_sw, s_kids, start,
                  key_mix_data):
        key_mix = jax.random.wrap_key_data(key_mix_data)
        if need_a2a:
            u_in = (
                jnp.pad(u_p, ((0, width_pad - int(width)), (0, 0)))
                if width_pad > int(width) else u_p
            )
            u_slab = lxkit.all_to_all(
                u_in, CAND, split_axis=0, concat_axis=1, tiled=True)
            my_rows = (start + lax.axis_index(CAND) * jnp.int32(width_loc)
                       + jnp.arange(width_loc, dtype=jnp.int32))
        else:
            u_slab = u_p
            my_rows = start + jnp.arange(width_loc, dtype=jnp.int32)

        def one_member(m_i, acc):
            if is_identity_perm:
                u_img = u_slab
            else:
                u_img = jnp.take(
                    u_slab, sym_perm[s_slot[m_i]], axis=1, mode="clip")
            u_img = jnp.where(s_trs[m_i], jnp.conj(u_img), u_img)
            xi = _qpsk_rows(jax.random.fold_in(key_mix, s_kids[m_i]), my_rows)
            return acc + (s_sw[m_i] * xi)[:, None] * u_img

        acc_slab = lax.fori_loop(
            jnp.int32(0), s_len, one_member, jnp.zeros_like(u_slab))
        if need_a2a:
            out = lxkit.all_to_all(
                acc_slab, CAND, split_axis=1, concat_axis=0, tiled=True)
            return out[:int(width)] if width_pad > int(width) else out
        return acc_slab

    star_mix_sm = shard_map(
        _star_mix, mesh=mesh,
        in_specs=(P(None, CAND), P(), P(), P(), P(), P(), P(), P(), P()),
        out_specs=P(None, CAND), check_vma=False)

    def build_gauss(Y, psi_r, psi_l, sym_perm, parent_ids, star_len, star_slot,
                    star_trs, star_sw, star_kids, star_kpos, key_data, starts,
                    valid_from):
        del star_kpos
        root_key = jax.random.wrap_key_data(key_data)
        key_fac = jax.random.fold_in(root_key, jnp.int32(0))
        key_mix_data = jax.random.key_data(
            jax.random.fold_in(root_key, jnp.int32(1)))

        def one_parent(Y, xs):
            face_r, face_l, pid, s_len, s_slot, s_trs, s_sw, s_kids = xs
            B_op = jnp.transpose(face_r, (1, 0, 2))            # (ns, nb_r, M)
            A_op = (B_op[:, left[0]:left[1], :] if nested
                    else jnp.transpose(face_l, (1, 0, 2)))     # (ns, nb_l, M)
            key_p = jax.random.fold_in(key_fac, pid)

            def one_tile(Y, tile):
                start, first_new = tile
                rows = start + jnp.arange(width, dtype=jnp.int32)
                u_p = jnp.zeros((width, int(m_pad)), jnp.complex128)
                for v, (perm_v, phase_v) in enumerate(vertices):
                    key_l = jax.random.fold_in(key_p, 2 * v)
                    key_b = jax.random.fold_in(key_p, 2 * v + 1)
                    g_l = _factor_rows(key_l, rows, nb_l, "gaussian")
                    g_b = _factor_rows(key_b, rows, nb_r, "gaussian")
                    a_l = jnp.conj(plan_l(jnp.broadcast_to(
                        jnp.conj(g_l)[None], (ns, width, nb_l)), A_op))
                    a_b = plan_r(jnp.broadcast_to(g_b[None], (ns, width, nb_r)), B_op)
                    if perm_v is None:
                        u_p = u_p + jnp.sum(a_l * a_b, axis=0)
                    else:
                        ph = jnp.asarray(phase_v, jnp.complex128)[:, None, None]
                        u_p = u_p + jnp.sum(
                            ph * a_l * a_b[jnp.asarray(perm_v, jnp.int32)], axis=0)
                contrib = scale * star_mix_sm(
                    u_p, sym_perm, s_len, s_slot, s_trs, s_sw, s_kids, start,
                    key_mix_data)
                active_row = (rows >= first_new) & (rows < int(n_rows))
                contrib = jnp.where(active_row[:, None], contrib,
                                    jnp.zeros((), contrib.dtype))
                zero = jnp.int32(0)
                cur = lax.dynamic_slice(Y, (zero, start, zero), (1, width, int(m_pad)))
                return lax.dynamic_update_slice(
                    Y, cur + contrib[None], (zero, start, zero)), None

            Y, _ = lax.scan(one_tile, Y, (starts, valid_from), unroll=1)
            return Y, None

        xs = (psi_r, psi_r if nested else psi_l, parent_ids, star_len,
              star_slot, star_trs, star_sw, star_kids)
        Y, _ = lax.scan(one_parent, Y, xs, unroll=1)
        return jax.lax.with_sharding_constraint(Y, cand)

    return jax.jit(build_gauss, donate_argnums=(0,), out_shardings=cand)


def sketch_from_parent_faces(
    Y,
    psi_r,
    psi_l,
    mesh: Mesh,
    *,
    n_rows: int,
    sym_perm_pad,
    is_identity_perm: bool,
    parent_ids,
    star_len,
    star_perm_slot,
    star_is_trs,
    star_sqrt_w,
    star_k_ids,
    star_k_pos,
    key_data,
    left_slice,
    factors: str = "gaussian",
    gamma_mode: str = "charge",
    n_k: int = 1,
    room_bytes: int | None = None,
):
    """Add one star-wedge parent batch's contribution to ``Y`` (donated).

    Computes the Khatri-Rao band contractions ONCE per IBZ star parent and
    expands them across every star member via ``sym_perm_pad`` and
    antiunitary conjugation ``star_is_trs`` with independent circularly
    symmetric QPSK mixing (``factors='gaussian'``) or exact deterministic
    row placement (``factors='exhaustive'``).  Preserves ``E[Y^H Y] = G_{q=0}``
    identically for both ``gamma_mode='charge'`` and ``'transverse'``.
    """
    _, n_rows_pad, m_pad = (int(v) for v in Y.shape)
    _, nb_r, ns, _ = (int(v) for v in psi_r.shape)
    vertices = sketch_vertices(gamma_mode)
    if vertices[0][0] is not None and ns != 4:
        raise ValueError(f"the transverse sketch needs four-component faces; got ns={ns}")
    if left_slice is not None:
        left = (int(left_slice[0]), int(left_slice[1]))
        nb_l = left[1] - left[0]
    else:
        left, nb_l = None, int(psi_l.shape[1])
    if m_pad % int(mesh.size):
        raise ValueError(f"sketch candidate carrier {m_pad} does not tile {mesh.size} ranks")
    if not 0 < int(n_rows) <= n_rows_pad:
        raise ValueError(f"sketch rows {n_rows} exceed the row carrier {n_rows_pad}")
    m_loc = m_pad // int(mesh.size)
    extra_slabs = 2 if (not is_identity_perm and int(mesh.size) > 1) else 0
    per_row = _C128 * ((2 * ns + 1 + extra_slabs) * m_loc + (1 + ns) * (nb_l + nb_r))
    if factors == "exhaustive":
        width, starts, valid_from = 1, np.zeros((1,), np.int32), np.zeros((1,), np.int32)
    else:
        width, starts, valid_from = _star_row_tile_plan(
            per_row, int(n_rows), n_rows_pad, mesh, bool(is_identity_perm))
    rep = NamedSharding(mesh, P())
    put = lambda a, dt: device_put_process_local(np.asarray(a, dtype=dt), rep)  # noqa: E731
    kernel = _sketch_star_kernel(
        mesh, nb_r, ns, m_pad, n_rows_pad, int(n_rows), int(width), left, nb_l,
        str(factors), vertices, bool(is_identity_perm), int(n_k))
    args = (
        Y, psi_r, psi_l, put(sym_perm_pad, np.int32),
        put(parent_ids, np.int32), put(star_len, np.int32),
        put(star_perm_slot, np.int32), put(star_is_trs, bool),
        put(star_sqrt_w, np.float64), put(star_k_ids, np.int32),
        put(star_k_pos, np.int32), put(key_data, np.uint32),
        put(starts, np.int32), put(valid_from, np.int32),
    )
    exe = _admitted(kernel, args, "kmeans candidate star-wedge sketch build (one parent batch)",
                    mesh, face=True, room_bytes=room_bytes)
    return exe(*args)


def _batch_bytes_per_k(mesh: Mesh, *, ns: int, m_pad: int, left, right,
                       ngkmax: int) -> float:
    """Per-rank bytes one k row of a batch keeps live: its faces and its share of the loader's transfer tile.

    Faces (``faces='cand'``): ``16 ns M_pad nb_faces / P``.  Transfer: the
    batch is one k tile of the loader (``common.wfn_transforms``
    ``_centroid_resident_bytes``), so every row of it holds, for one band
    tile ``b`` at a time, its G-flat rows and the raw parent window
    (``2 16 ns ngkmax b / P``), the replicated phase row (``16 ngkmax``),
    the band-sharded centroid samples and their face
    (``2 16 ns M_pad b / P``).  A batch sized on the faces alone moved all
    its G-flat rows unpriced (a one-batch sketch: every k at once).
    """
    from runtime.padding import padded_axis
    p = int(mesh.size)
    nb_faces = candidate_band_carrier(right[1] - right[0], mesh, 64) + (
        0 if left_band_slice(left, right) is not None
        else candidate_band_carrier(left[1] - left[0], mesh, 64))
    widths = [right[1] - right[0]] + (
        [] if left_band_slice(left, right) is not None else [left[1] - left[0]])
    band_tile = max(padded_axis(min(int(w), 64), p, name="candidate WFN band tile").carrier
                    for w in widths)
    faces = float(_C128 * ns * m_pad * nb_faces) / p
    transfer = (float(_C128 * ns * band_tile) * 2.0 * (int(ngkmax) + int(m_pad)) / p
                + float(_C128 * int(ngkmax)))
    return faces + transfer


def build_sketch_q0_via_loadwfns(
    wfn,
    sym,
    cand_idx,
    mesh_xy: Mesh,
    *,
    n_rows: int,
    seed: int,
    band_range_left: tuple[int, int],
    band_range_right: tuple[int, int],
    band_norms=None,
    k_weights=None,
    bispinor: bool = False,
    gamma_mode: str = "charge",
    band_chunk_size: int = 64,
    memory_per_device_gb: float | None = None,
    factors: str = "gaussian",
    verbose: bool = False,
    room_bytes: int | None = None,
):
    """The q=0 candidate sketch over fixed-tile full-BZ k batches.

    The k batches and their weights come from
    :func:`centroid.candidates.candidate_k_schedule` and the faces from
    :func:`~centroid.candidates.load_candidate_faces`: the loader delivers
    the one face the sketch reads, ``faces='cand'``, every rank's own
    candidate columns with every band.

    Parameters
    ----------
    wfn, sym : the open ``WfnLoader`` and its ``SymMaps``.
    cand_idx : (M, 3) int FFT-grid indices of the candidates.
    mesh_xy : the ``('x','y')`` mesh.
    n_rows : sketch rows ``r'``.
    seed : the PRNG seed (``jax.random.key``).
    band_range_left, band_range_right : 0-based half-open band windows.
    band_norms : (nbands,) or None
        Pseudoband norms; both faces are divided by ``max(norm, 1)`` (charge
        channel only).
    k_weights : (nk_tot,) or None
        Normalized nonnegative full-BZ quadrature weights (``None``: uniform).
    bispinor : the four-component carrier (required by ``'transverse'``).
    gamma_mode : ``'charge'`` (the pair density) or ``'transverse'`` (the
        three stacked Dirac currents, :func:`sketch_vertices`).
    band_chunk_size, memory_per_device_gb : the loader's band tile and budget.
    factors : ``'gaussian'`` (production) or ``'exhaustive'``
        (``n_rows = n_v N_k n_L n_B``; ``Y^H Y`` is the Gram exactly).

    Returns
    -------
    Y : (1, R, M_pad) complex128 at ``P(None, None, CAND)``; pad rows and
        columns zero.
    """
    from runtime.padding import padded_mu_extent
    left = (int(band_range_left[0]), int(band_range_left[1]))
    right = (int(band_range_right[0]), int(band_range_right[1]))
    nb_l, nb_r = left[1] - left[0], right[1] - right[0]
    if min(nb_l, nb_r) <= 0:
        raise ValueError("candidate sketch band windows must be nonempty")
    M = int(np.asarray(cand_idx).shape[0])
    m_pad = padded_mu_extent(M, mesh_xy)
    ns = 4 if bispinor else int(wfn.nspinor)
    per_k = _batch_bytes_per_k(mesh_xy, ns=ns, m_pad=m_pad, left=left, right=right,
                               ngkmax=int(wfn.ngkmax))
    n_v = len(sketch_vertices(gamma_mode))
    key_data = np.asarray(jax.random.key_data(jax.random.key(int(seed))))
    Y = _zero_kernel(mesh_xy, sketch_row_carrier(n_rows, mesh_xy), int(m_pad))()
    from common.gpu_utils import device_budget_bytes as _sk_build_budget
    from lxkit import memory as _sk_build_mem
    _sk_build_budget()
    _sk_build_room = (
        max(0, int(room_bytes)) if room_bytes is not None
        else int(_sk_build_mem.room(bucketed=False))
    )

    star_plan = candidate_star_wedge_plan(wfn, sym, cand_idx, k_weights, per_k)
    if star_plan is not None:
        if factors == "exhaustive" and int(n_rows) != n_v * star_plan.nk * nb_l * nb_r:
            raise ValueError(f"the exhaustive sketch needs r' = n_v N_k n_L n_B = "
                             f"{n_v * star_plan.nk * nb_l * nb_r}; got {int(n_rows)}")
        if m_pad > M:
            tail = np.broadcast_to(
                np.arange(M, m_pad, dtype=np.int32),
                (star_plan.sym_perm.shape[0], m_pad - M))
            sym_perm_pad = np.ascontiguousarray(
                np.concatenate([star_plan.sym_perm, tail], axis=1))
        else:
            sym_perm_pad = np.ascontiguousarray(star_plan.sym_perm, dtype=np.int32)
        for p0 in range(0, star_plan.n_parents, star_plan.k_batch):
            p1 = min(star_plan.n_parents, p0 + star_plan.k_batch)
            _, left_slice, psi_l, psi_r = load_candidate_faces(
                wfn, sym, cand_idx, mesh_xy, left_range=left, right_range=right,
                bispinor=bispinor, band_norms=band_norms,
                band_chunk_size=band_chunk_size,
                memory_per_device_gb=memory_per_device_gb,
                full_k_rows=tuple(int(k) for k in star_plan.parent_full_rows[p0:p1]),
                verbose=verbose)
            with timing.section("sketch.kron"):
                Y = sketch_from_parent_faces(
                    Y, psi_r, psi_l, mesh_xy, n_rows=int(n_rows),
                    sym_perm_pad=sym_perm_pad,
                    is_identity_perm=star_plan.is_identity_perm,
                    parent_ids=star_plan.parent_wfn_rows[p0:p1],
                    star_len=star_plan.star_len[p0:p1],
                    star_perm_slot=star_plan.star_perm_slot[p0:p1],
                    star_is_trs=star_plan.star_is_trs[p0:p1],
                    star_sqrt_w=star_plan.star_sqrt_w[p0:p1],
                    star_k_ids=star_plan.star_k_ids[p0:p1],
                    star_k_pos=star_plan.star_k_pos[p0:p1],
                    key_data=key_data, left_slice=left_slice,
                    factors=factors, gamma_mode=gamma_mode, n_k=star_plan.nk,
                    room_bytes=_sk_build_room)
                Y.block_until_ready()
            for face in (psi_l, psi_r):
                if face is not None and not face.is_deleted():
                    face.delete()
            del psi_l, psi_r
        if verbose:
            log.debug(f"[centroid-sketch] star-wedge k batches: "
                      f"parents={star_plan.n_parents}/{star_plan.nk} "
                      f"(r_k={star_plan.nk / star_plan.n_parents:.2f}x), "
                      f"batch={star_plan.k_batch}, chunks={star_plan.n_chunks}, "
                      f"faces<={per_k * star_plan.k_batch / 2**30:.2f} GiB/device")
        return Y

    rows_sel, weights, nk, _, k_batch, n_chunks = candidate_k_schedule(
        wfn, sym, k_weights, per_k)
    if factors == "exhaustive" and int(n_rows) != n_v * nk * nb_l * nb_r:
        raise ValueError(f"the exhaustive sketch needs r' = n_v N_k n_L n_B = "
                         f"{n_v * nk * nb_l * nb_r}; got {int(n_rows)}")
    for k0 in range(0, nk, k_batch):
        k1 = min(nk, k0 + k_batch)
        _, left_slice, psi_l, psi_r = load_candidate_faces(
            wfn, sym, cand_idx, mesh_xy, left_range=left, right_range=right,
            bispinor=bispinor, band_norms=band_norms,
            band_chunk_size=band_chunk_size,
            memory_per_device_gb=memory_per_device_gb,
            full_k_rows=tuple(int(k) for k in rows_sel[k0:k1]),
            verbose=verbose)
        with timing.section("sketch.kron"):
            Y = sketch_from_faces(
                Y, psi_r, psi_l, mesh_xy, n_rows=int(n_rows),
                sqrt_w=np.sqrt(weights[k0:k1]), k_ids=rows_sel[k0:k1],
                k_pos=np.arange(k0, k1), key_data=key_data,
                left_slice=left_slice, factors=factors, gamma_mode=gamma_mode,
                n_k=nk, room_bytes=_sk_build_room)
            Y.block_until_ready()
        for face in (psi_l, psi_r):
            if face is not None and not face.is_deleted():
                face.delete()
        del psi_l, psi_r
    if verbose:
        log.debug(f"[centroid-sketch] k batches: nk={nk}, batch={k_batch}, "
                  f"chunks={n_chunks}, faces<={per_k * k_batch / 2**30:.2f} GiB/device")
    return Y


# ═══════════════════════════════════════════════════════════════════════
# Orbit-blocked near-greedy QRCP on the sketch
# ═══════════════════════════════════════════════════════════════════════

def _panel_bytes() -> int:
    """Panel bytes of the deflation and the column norms: one fixed tile, not less.

    ``distrib_la.project_out`` and ``column_norms`` stream each rank's
    columns in panels of this many bytes, so no program holds a second copy
    of the sketch.  On an A100 at the N_mu = 45k P4 shape (R = 49536) a
    block's deflation takes 380 ms at one tile (w = 1299 columns;
    whole-block 387 ms) and 463 ms at a quarter tile, where the projection's
    (128 x w) output keeps too few SMs busy.
    """
    from runtime.tiles import TILE_BYTES
    return int(TILE_BYTES)


@lru_cache(maxsize=None)
def _residual_kernel(mesh: Mesh):
    """``d(a) = ||Y[:, a]||^2`` at ``P(CAND)``, streamed over local column panels (Y unchanged)."""

    def residual(Y):
        return distrib_la.column_norms(Y, mesh=mesh, panel_bytes=_panel_bytes(),
                                       spec=P(None, None, CAND))[0]

    return jax.jit(residual, out_shardings=NamedSharding(mesh, P(CAND)))


def _right_solve_upper_h(B, L):
    """``X`` with ``X L^H = B`` for lower-triangular ``L`` (a right triangular solve).

    ``(X L^H)^T = conj(L) X^T``, so ``X^T`` solves the lower system
    ``conj(L) X^T = B^T``.
    """
    return solve_triangular(jnp.conj(L), B.T, lower=True).T


@lru_cache(maxsize=None)
def _select_block_kernel(mesh: Mesh, m_pad: int, n_rows_pad: int, n_rows: int,
                         n_groups: int, s_max: int, n_slots: int, gamma: float,
                         chunk: int | None = None):
    """One block of the orbit-blocked selection (tiled BLAS-3 Gram Cholesky + CholQR)."""
    G = int(n_groups)
    s_max = int(s_max)
    n_slots = int(n_slots)
    m_b = n_slots * s_max
    deflate_ch = _deflate_chunk(int(n_rows_pad), m_b) if chunk is None else int(chunk)
    t_pad = _basis_width(m_b, chunk=deflate_ch)
    if t_pad < s_max:
        t_pad = -(-s_max // deflate_ch) * deflate_ch
    b_chol = _cholesky_panel_width(m_b, s_max)
    m_loc = int(m_pad) // int(mesh.size)
    r_true = float(n_rows)
    cand1 = P(CAND)
    rep = NamedSharding(mesh, P())
    minus_inf = -jnp.inf
    tiny = float(np.finfo(np.float64).tiny)

    def _scores(d, active, gid, floor):
        part = jax.ops.segment_sum(
            jnp.where(active & (d > floor), d, 0.0), gid,
            num_segments=G + 1, indices_are_sorted=False)
        return ordered_psum(part, CAND)

    scores_sm = shard_map(_scores, mesh=mesh, in_specs=(cand1, cand1, cand1, P()),
                          out_specs=P(), check_vma=False)

    def _block(Y, ids):
        local = ids - lax.axis_index(CAND) * m_loc
        own = (ids >= 0) & (local >= 0) & (local < m_loc)
        cols = jnp.take(Y[0], jnp.clip(local, 0, m_loc - 1), axis=1)
        cols = jnp.where(own[None, :], cols, jnp.zeros((), Y.dtype))
        C = lax.psum_scatter(cols, CAND, scatter_dimension=0, tiled=True)  # exact-reduce: one owner per column, zeros elsewhere
        return C, distrib_la.replicated_gram(C, axes=CAND)

    block_sm = shard_map(_block, mesh=mesh, in_specs=(P(None, None, CAND), P()),
                         out_specs=(P(CAND, None), P()), check_vma=False)

    def _basis(C, sel, L_sel, n_dir):
        pad = sel < 0
        Cs = jnp.take(C, jnp.clip(sel, 0, m_b - 1), axis=1)
        Cs = jnp.where(pad[None, :], jnp.zeros((), C.dtype), Cs)
        eye_t = jnp.eye(t_pad, dtype=C.dtype)
        l1_diag = jnp.real(jnp.diag(L_sel))
        l1_ok = jnp.all(jnp.isfinite(L_sel)) & jnp.all(l1_diag > 0.0)
        L_sel_safe = jnp.where(l1_ok, L_sel, eye_t)
        X = _right_solve_upper_h(Cs, L_sel_safe)
        H2 = distrib_la.replicated_gram(X, axes=CAND)
        H2 = 0.5 * (H2 + jnp.conj(H2.T))
        H2 = jnp.where(pad[:, None] | pad[None, :], jnp.zeros((), H2.dtype), H2)
        diag_idx = jnp.arange(t_pad)
        H2 = H2.at[diag_idx, diag_idx].add(pad.astype(H2.dtype))
        L2 = jnp.linalg.cholesky(H2)
        d2 = jnp.real(jnp.diag(L2))
        chol_ok = (
            l1_ok
            & jnp.all(jnp.isfinite(L2))
            & (jnp.min(d2) > 0.5)
            & (jnp.max(jnp.abs(H2 - eye_t)) < 1.0e-2)
        )
        # Agree across CAND shards before branching into _tsqr_svd_guarded's collectives so
        # 1-ULP cuSOLVER Cholesky differences across GPUs can never split ranks across branches.
        chol_ok = lax.pmin(chol_ok.astype(jnp.int32), CAND) > 0
        L2_safe = jnp.where(chol_ok, L2, eye_t)
        X_chol = _right_solve_upper_h(X, L2_safe)

        def _tsqr_svd(Cs_in):
            q_cur, r_cur = jnp.linalg.qr(Cs_in, mode="reduced")
            for ax_name in CAND:
                ax_size = int(mesh.shape[ax_name])
                if ax_size > 1:
                    h_in = r_cur.shape[0]
                    r_stack = lax.all_gather(r_cur, ax_name, axis=0, tiled=True)
                    q_up, r_cur = jnp.linalg.qr(r_stack, mode="reduced")
                    is_ax0 = lax.axis_index(ax_name) == 0
                    q_up = ordered_psum(
                        jnp.where(is_ax0, q_up, jnp.zeros_like(q_up)),
                        ax_name,
                    )
                    r_cur = ordered_psum(
                        jnp.where(is_ax0, r_cur, jnp.zeros_like(r_cur)),
                        ax_name,
                    )
                    start = lax.axis_index(ax_name) * h_in
                    q_sl = lax.dynamic_slice_in_dim(q_up, start, h_in, axis=0)
                    q_cur = q_cur @ q_sl
            u_r, s_vals, _ = distrib_la.svd_local(r_cur, full_matrices=False)
            if int(mesh.size) > 1:
                is_r0 = jnp.bool_(True)
                for ax_name in CAND:
                    is_r0 = is_r0 & (lax.axis_index(ax_name) == 0)
                u_r = ordered_psum(
                    jnp.where(is_r0, u_r, jnp.zeros_like(u_r)),
                    CAND,
                )
                s_vals = ordered_psum(
                    jnp.where(is_r0, s_vals, jnp.zeros_like(s_vals)),
                    CAND,
                )
            s_max = jnp.max(s_vals)
            keep = (s_max > 0.0) & (s_vals > 1.0e-12 * s_max)
            u_masked = jnp.where(keep[None, :], u_r, jnp.zeros((), u_r.dtype))
            q_fb = q_cur @ u_masked
            k_r = q_fb.shape[1]
            if k_r < t_pad:
                q_fb = jnp.pad(q_fb, ((0, 0), (0, t_pad - k_r)))
            return q_fb, jnp.sum(keep).astype(jnp.int32)

        def _tsqr_svd_guarded(Cs_in):
            # All ranks hold identical finite status via logical all-reduce on CAND.
            cs_fin = lax.pmin(jnp.all(jnp.isfinite(Cs_in)).astype(jnp.int32), CAND) > 0
            return lax.cond(
                cs_fin,
                _tsqr_svd,
                lambda z: (jnp.full_like(z, jnp.nan), jnp.int32(0)),
                Cs_in,
            )

        X_out, n_dir_out = lax.cond(
            chol_ok,
            lambda _: (X_chol, n_dir),
            _tsqr_svd_guarded,
            Cs,
        )
        Q_full = lax.all_gather(X_out, CAND, axis=0, tiled=True)
        return Q_full, n_dir_out, jnp.all(jnp.isfinite(Q_full))

    basis_sm = shard_map(_basis, mesh=mesh, in_specs=(P(CAND, None), P(), P(), P()),
                         out_specs=(P(), P(), P()), check_vma=False)

    def step(Y, d, active, gid, members, sizes, chosen, remaining, floor0, t_done):
        t0 = t_done.astype(jnp.float64)

        def shrink(n_dir):
            return jnp.maximum(r_true - t0 - n_dir.astype(jnp.float64), 1.0) / r_true

        sh0 = shrink(jnp.int32(0))
        values = scores_sm(d, active, gid, floor0 * sh0)
        eligible = ((sizes > 0) & ~chosen & (sizes <= remaining)
                    & (jnp.arange(G + 1) < G))
        scores = jnp.where(eligible, values / jnp.maximum(
            sizes.astype(values.dtype), 1.0), minus_inf)
        top_s, top_o = lax.top_k(scores, n_slots)
        slot_ok = top_s > minus_inf
        s0 = top_s[0] / sh0
        ids = jnp.where(slot_ok[:, None], members[top_o], -1).reshape(m_b)
        col_ok = ids >= 0
        slot_size = jnp.where(slot_ok, sizes[top_o], 0)
        C, H = block_sm(Y, ids)
        dd0 = jnp.where(col_ok, jnp.real(jnp.diagonal(H)), 0.0)

        slot_offsets = jnp.arange(s_max, dtype=jnp.int32)

        def accept_slot(j, st):
            (dd, used, L, sel, n_dir, opiv, odtk, n_pts,
             done, rem, n_acc, acc, H_rem, P_blk, p_cnt) = st
            base = j * s_max
            cols = base + slot_offsets
            n_members = slot_size[j]

            def _flush_panel(state_h):
                h_cur, p_cur, _ = state_h
                h_next = h_cur - jnp.einsum(
                    "ib,jb->ij", p_cur, jnp.conj(p_cur), optimize=True)
                return h_next, jnp.zeros_like(p_cur), jnp.int32(0)

            def _keep_panel(state_h):
                return state_h

            def member_cond(carry):
                return carry[0] < n_members

            def member_body(carry):
                (k, dd, used, L, sel, n_dir, opiv, odtk, n_pts,
                 H_rem, P_blk, p_cnt) = carry
                live = col_ok[cols] & ~used[cols]
                q = jnp.argmax(jnp.where(live, dd[cols], minus_inf)).astype(jnp.int32)
                p = base + q
                there = live[q]
                sh = shrink(n_dir)
                take = there & (dd[p] > floor0 * sh)
                piv_val = jnp.sqrt(jnp.maximum(dd[p], tiny))
                # Byte-bounded tiled pivoted Cholesky column on Schur complement
                # H_rem = H - L_flushed L_flushed^H minus active panel P_blk.
                l = (H_rem[:, p] - P_blk @ jnp.conj(P_blk[p, :])) / piv_val
                l = jnp.where(used | ~col_ok, jnp.zeros((), l.dtype), l)
                l = l.at[p].set(piv_val.astype(l.dtype))
                slot = jnp.minimum(n_dir, t_pad - 1)
                L = L.at[:, slot].set(jnp.where(take, l, L[:, slot]))
                sel = sel.at[slot].set(jnp.where(take, p, sel[slot]))
                p_slot = jnp.minimum(p_cnt, b_chol - 1)
                P_blk = P_blk.at[:, p_slot].set(jnp.where(take, l, P_blk[:, p_slot]))
                p_cnt_next = p_cnt + take.astype(jnp.int32)
                H_rem, P_blk, p_cnt_next = lax.cond(
                    p_cnt_next >= b_chol, _flush_panel, _keep_panel,
                    (H_rem, P_blk, p_cnt_next))
                dd_new = jnp.where(take, dd - jnp.abs(l) ** 2, dd)
                dd_new = dd_new.at[p].set(jnp.where(there, 0.0, dd_new[p]))
                at = jnp.minimum(n_pts, m_b - 1)
                opiv = opiv.at[at].set(jnp.where(there, ids[p], opiv[at]))
                odtk = odtk.at[at].set(jnp.where(there, jnp.where(take, dd[p] / sh, 0.0),
                                                 odtk[at]))
                used = used.at[p].set(used[p] | there)
                return (k + jnp.int32(1), dd_new, used, L, sel,
                        n_dir + take.astype(jnp.int32), opiv,
                        odtk, n_pts + there.astype(jnp.int32),
                        H_rem, P_blk, p_cnt_next)

            carry = lax.while_loop(
                member_cond, member_body,
                (jnp.int32(0), dd, used, L, sel, n_dir, opiv, odtk, n_pts,
                 H_rem, P_blk, p_cnt))
            (_, dd, used, L, sel, n_dir, opiv, odtk, n_pts,
             H_rem, P_blk, p_cnt) = carry
            acc = acc.at[n_acc].set(top_o[j])
            return (dd, used, L, sel, n_dir, opiv, odtk, n_pts, done.at[j].set(True),
                    rem - slot_size[j], n_acc + 1, acc, H_rem, P_blk, p_cnt)

        def slot_step(_, carry):
            st, stopped = carry
            dd, used, *_rest = st
            done, rem, n_acc = st[8], st[9], st[10]
            sh = shrink(st[4])
            live = jnp.where(col_ok & ~used & (dd > floor0 * sh), dd, 0.0)
            in_block = live.reshape(n_slots, s_max).sum(axis=1) / (
                jnp.maximum(slot_size.astype(dd.dtype), 1.0) * sh)
            ok = slot_ok & ~done & (slot_size <= rem) & ((st[4] + slot_size) <= t_pad)
            masked = jnp.where(ok, in_block, minus_inf)
            j = jnp.argmax(masked).astype(jnp.int32)
            accept = (~stopped & (masked[j] > minus_inf)
                      & ((n_acc == 0) | (masked[j] >= gamma * s0)))
            st = lax.cond(accept, partial(accept_slot, j), lambda s: s, st)
            return st, stopped | ~accept

        st0 = (dd0, jnp.zeros((m_b,), bool), jnp.zeros((m_b, t_pad), C.dtype),
               jnp.full((t_pad,), -1, jnp.int32), jnp.int32(0),
               jnp.full((m_b,), -1, jnp.int32), jnp.zeros((m_b,), jnp.float64),
               jnp.int32(0), jnp.zeros((n_slots,), bool), remaining, jnp.int32(0),
               jnp.full((n_slots,), -1, jnp.int32),
               H, jnp.zeros((m_b, b_chol), C.dtype), jnp.int32(0))
        st, _ = lax.fori_loop(0, n_slots, slot_step, (st0, jnp.bool_(False)))
        (_, _, L, sel, n_dir, opiv, odtk, n_pts, _, rem, n_acc, acc, _, _, _) = st
        pad = sel < 0
        L_sel = jnp.take(L, jnp.clip(sel, 0, m_b - 1), axis=0)
        L_sel = jnp.where(pad[:, None], jnp.zeros((), L.dtype), L_sel)
        diag_idx = jnp.arange(t_pad)
        L_sel = jnp.tril(L_sel).at[diag_idx, diag_idx].add(pad.astype(L.dtype))
        Q, n_dir_eff, q_finite = basis_sm(C, sel, L_sel, n_dir)
        took = jnp.zeros((G + 1,), bool).at[jnp.where(acc >= 0, acc, G)].set(True)
        took = took.at[G].set(False)
        scores_finite = jnp.all(jnp.isfinite(values))
        s0_ok = jnp.where(jnp.any(eligible), jnp.isfinite(s0), jnp.bool_(True))
        finite_ok = q_finite & scores_finite & jnp.all(jnp.isfinite(odtk)) & s0_ok
        return (Q, opiv, odtk, n_acc, n_pts, n_dir_eff, s0, active & ~took[gid],
                chosen | took, rem, finite_ok)

    out = (rep, rep, rep, rep, rep, rep, rep, NamedSharding(mesh, cand1), rep, rep, rep)
    return jax.jit(step, out_shardings=out)


@lru_cache(maxsize=None)
def _deflate_kernel(mesh: Mesh, chunk: int):
    """``Y <- Y - Q (Q^H Y)`` once, byte-bounded ``chunk`` columns of ``Q`` at a time; Y donated."""
    cand = NamedSharding(mesh, P(None, None, CAND))

    def deflate(Y, Q, n_dir, active):
        Y, d = distrib_la.project_out(Y, Q[None], n_dir, mesh=mesh,
                                      panel_bytes=_panel_bytes(),
                                      spec=P(None, None, CAND), chunk=int(chunk))
        d = d[0]
        trace = jnp.sum(jnp.where(active, d, 0.0))
        d_finite = jnp.all(jnp.isfinite(d)) & jnp.isfinite(trace)
        return Y, d, trace, d_finite

    out = (cand, NamedSharding(mesh, P(CAND)), NamedSharding(mesh, P()), NamedSharding(mesh, P()))
    return jax.jit(deflate, donate_argnums=(0,), out_shardings=out)


def sketch_block_select(Y, mesh: Mesh, *, group_id, n_groups: int,
                        point_budget: int, n_slots: int, gamma: float,
                        n_rows: int | None = None, tol_rel: float | None = None,
                        verbose: bool = False,
                        room_bytes: int | None = None):
    """Orbit-blocked near-greedy QRCP on the sketch under a point budget.

    The semantics of a greedy group-block pivoted Cholesky on
    ``Y^H Y``: whole groups only; a group is admitted only if it fits the
    remaining point budget; groups are ranked by mean residual over their
    members (residuals above the floor); every member of an admitted group
    is pivoted, largest residual first; members at or below the floor
    ``tol_rel * max d0`` (``tol_rel=None``: ``sqrt(eps)``) are delivered
    with zero ``d_taken``; the select stops when no remaining group fits.
    ``n_slots = 1`` with ``gamma = 1`` is exactly that greedy order.  Every
    residual is read as the unbiased ``d r'/(r' - t)`` (module docstring).

    Parameters
    ----------
    Y : (1, R, M_pad) complex128 at ``P(None, None, CAND)``
        The sketch, ``R`` a multiple of the mesh size (rows ``>= r'`` zero);
        donated (deflated in place, released on return).
    mesh : the ``('x','y')`` mesh.
    group_id : (M,) int
        Dense group labels in ``[0, n_groups)`` (pads are added here).
    n_groups : number of groups.
    point_budget : points to deliver at most.
    n_slots : groups gathered per block (``b``).
    gamma : the in-block acceptance cut, ``0 < gamma <= 1``.
    n_rows : ``r'`` (``None``: ``R``), the sketch's row count for the
        unbiased residuals.

    Returns
    -------
    ``(piv, rank, d_final, d_taken, trR_over_trG, psd_info, n_blocks, d0max)``:
    the point pivot order ``(n,)``; the directions above the floor; the
    unbiased residual ``(M,)`` on host (zero on picked points); the unbiased
    picked residuals ``(n,)``; the residual trace over the initial trace at
    each block boundary ``(n_blocks + 1,)``; ``(0.0, -1, -1)`` (PSD by
    construction); the block count; ``max d0``.
    """
    _, n_rows_pad, m_pad = (int(v) for v in Y.shape)
    if n_rows_pad % int(mesh.size):
        raise ValueError(f"sketch row carrier {n_rows_pad} does not tile {mesh.size} ranks")
    r_true = int(n_rows_pad if n_rows is None else n_rows)
    gid = np.asarray(group_id, dtype=np.int32)
    M = int(gid.shape[0])
    G = int(n_groups)
    sizes = np.bincount(gid, minlength=G).astype(np.int32)
    s_max = int(sizes.max())
    n_slots = max(1, min(int(n_slots), G))
    deflate_chunk = _deflate_chunk(n_rows_pad, n_slots * s_max)
    t_pad = _basis_width(n_slots * s_max, chunk=deflate_chunk)
    if t_pad < s_max:
        t_pad = -(-s_max // deflate_chunk) * deflate_chunk
    order = np.argsort(gid, kind="stable")
    starts = np.concatenate([[0], np.cumsum(sizes)])
    members = np.full((G + 1, s_max), -1, dtype=np.int32)
    if M > 0:
        sorted_gid = gid[order]
        col_pos = np.arange(M, dtype=np.int64) - starts[sorted_gid]
        members[sorted_gid, col_pos] = order.astype(np.int32)
    sizes_s = np.concatenate([sizes, [0]]).astype(np.int32)
    cand = NamedSharding(mesh, P(CAND))
    rep = NamedSharding(mesh, P())
    put = lambda a, dt: device_put_process_local(np.asarray(a, dtype=dt), rep)  # noqa: E731
    gid_pad = np.full((m_pad,), G, dtype=np.int32)
    gid_pad[:M] = gid
    active_host = np.zeros((m_pad,), dtype=bool)
    active_host[:M] = True
    gid_dev = device_put_process_local(gid_pad, cand)
    active = device_put_process_local(active_host, cand)
    members_dev = put(members, np.int32)
    sizes_dev = put(sizes_s, np.int32)
    chosen = put(np.zeros((G + 1,)), bool)
    remaining = put(int(point_budget), np.int32)

    d = _residual_kernel(mesh)(Y)
    d0 = np.asarray(_mh.process_allgather(d, tiled=True))[:M]
    d0max = float(d0.max())
    if not (np.isfinite(d0max) and np.all(np.isfinite(d0))):
        Y.delete()
        raise RuntimeError(
            "GATE sketch_select_nonfinite: non-finite initial sketch diagonal"
        )
    trG = float(d0.sum())
    tol = (float(np.sqrt(np.finfo(np.float64).eps)) if tol_rel is None
           else float(tol_rel))
    floor0 = put(tol * d0max, np.float64)

    select = _select_block_kernel(mesh, m_pad, n_rows_pad, r_true, G, s_max,
                                  n_slots, float(gamma), chunk=deflate_chunk)
    deflate = _deflate_kernel(mesh, deflate_chunk)
    piv_parts, dtk_parts, traces = [], [], []
    n_blocks = 0
    t_done = 0
    wall = {"block": 0.0, "deflate": 0.0}
    from common.gpu_utils import device_budget_bytes as _sk_sel_budget
    from lxkit import memory as _sk_sel_mem
    _sk_sel_budget()
    _sk_sel_room = (
        max(0, int(room_bytes)) if room_bytes is not None
        else int(_sk_sel_mem.room(bucketed=False))
    )
    started = time.perf_counter()
    while True:
        args = (Y, d, active, gid_dev, members_dev, sizes_dev, chosen, remaining,
                floor0, put(t_done, np.int32))
        exe = _admitted(select, args, "kmeans sketch select block", mesh,
                        face=False, room_bytes=_sk_sel_room)
        t_b = time.perf_counter()
        (Q, piv_b, dtk_b, n_acc, n_pts, n_dir_dev, s0, active, chosen,
         remaining, finite_ok) = exe(*args)
        if not bool(finite_ok):
            del Q
            Y.delete()
            raise RuntimeError(
                f"GATE sketch_select_nonfinite: non-finite basis or residual at block {n_blocks + 1}"
            )
        n_acc, n_pts, n_dir = int(n_acc), int(n_pts), int(n_dir_dev)
        wall["block"] += time.perf_counter() - t_b
        if n_acc == 0:
            del Q
            break
        if n_dir > 0:
            dargs = (Y, Q, n_dir_dev, active)
            dexe = _admitted(deflate, dargs, "kmeans sketch deflation (one pass)",
                             mesh, face=True, room_bytes=_sk_sel_room)
            t_b = time.perf_counter()
            Y, d, trace, d_finite = dexe(*dargs)
            jax.block_until_ready(d)
            wall["deflate"] += time.perf_counter() - t_b
            if not bool(d_finite):
                del Q
                Y.delete()
                raise RuntimeError(
                    f"GATE sketch_select_nonfinite: non-finite deflated residual at block {n_blocks + 1}"
                )
        else:
            trace = jnp.sum(jnp.where(active, d, 0.0))
        del Q
        t_done += n_dir
        piv_parts.append(np.asarray(piv_b)[:n_pts])
        dtk_parts.append(np.asarray(dtk_b)[:n_pts])
        traces.append(trace)
        n_blocks += 1
        if verbose:
            log.debug(f"[centroid-sketch-block] block={n_blocks} orbits={n_acc} "
                      f"points={n_pts} directions={n_dir} t={t_done} "
                      f"delivered={sum(p.size for p in piv_parts)}/{int(point_budget)} "
                      f"lead_score={float(s0):.3e} "
                      f"elapsed_s={time.perf_counter() - started:.3f}")
    log.debug(f"[centroid-sketch] select phases: blocks={n_blocks} directions={t_done} "
              f"block_s={wall['block']:.3f} deflate_s={wall['deflate']:.3f} "
              f"block_columns={n_slots * s_max} basis_width={t_pad}")
    unbias = float(r_true) / max(float(r_true - t_done), 1.0)
    d_final = unbias * np.asarray(_mh.process_allgather(
        jnp.where(active, d, 0.0), tiled=True))[:M]
    Y.delete()
    piv = (np.concatenate(piv_parts) if piv_parts else np.zeros((0,), np.int32))
    d_taken = (np.concatenate(dtk_parts) if dtk_parts else np.zeros((0,)))
    rank = int(np.sum(d_taken > tol * d0max))
    tr = np.asarray([1.0] + [float(t) / trG if trG > 0 else 0.0 for t in traces])
    if not (np.all(np.isfinite(d_final)) and np.all(np.isfinite(d_taken)) and np.all(np.isfinite(tr))):
        raise RuntimeError(
            "GATE sketch_select_nonfinite: non-finite final sketch residuals or trace"
        )
    return piv, rank, d_final, d_taken, tr, (0.0, -1, -1), n_blocks, d0max


# ═══════════════════════════════════════════════════════════════════════
# End-to-end wrapper: the centroid driver's prune
# ═══════════════════════════════════════════════════════════════════════

def _memory_proposal(mesh: Mesh, *, n_rows_pad: int, m_pad: int, ns: int,
                     nb_r: int, faces_per_rank: float, m_b: int):
    """The closed-form proposal of the sketch's per-rank live set.

    ``operands``: the sketch ``16 R M_pad / P`` (spread) and one k batch's
    WFN faces (``faces='cand'``, spread).  ``xla``: the larger of the build
    workspace (one transposed right face ``16 ns nb_r M_pad / P`` plus the
    fixed row tile ``TILE_BYTES``), the select block (the gather buffer
    ``16 R m_b``, the slabs and their CholQR copies ``3 16 R t / P`` and the
    replicated basis ``16 R t``, ``t`` the chunk-padded block width) and the
    deflation (one streamed panel and its update, two fixed tiles).  The
    executables are admitted at their own compiled prices when they run.
    """
    from lxkit import memory
    from runtime.tiles import TILE_BYTES
    ranks = int(mesh.size)
    t_pad = _basis_width(m_b, n_rows_pad=n_rows_pad)
    build = (_C128 * ns * nb_r * m_pad, float(TILE_BYTES))         # spread, fixed
    select = (3 * _C128 * n_rows_pad * t_pad,
              _C128 * n_rows_pad * (m_b + t_pad))
    deflate = (0.0, 2.0 * TILE_BYTES)
    xla = max((build, select, deflate), key=lambda t: t[0] / ranks + t[1])
    return memory.Price(
        operands=memory.Term(0.0, float(faces_per_rank * ranks + _C128 * n_rows_pad * m_pad),
                             "sketch 16 R M/P and one k batch's WFN faces and transfer tile"),
        xla=memory.Term(float(xla[1]), float(xla[0]),
                        "sketch build tile / select block / deflation (closed form)"),
        ranks=ranks, label="kmeans candidate sketch (proposal)")


def _device_peak_bytes() -> int | None:
    peaks = []
    for device in jax.local_devices():
        stats = device.memory_stats() or {}
        if stats.get("peak_bytes_in_use") is not None:
            peaks.append(int(stats["peak_bytes_in_use"]))
    return max(peaks) if peaks else None


def prune_candidates_by_sketch(
    wfn,
    sym,
    cand_idx: np.ndarray,
    n_keep: int,
    mesh: Mesh,
    *,
    band_range_left: tuple[int, int],
    band_range_right: tuple[int, int],
    band_norms: np.ndarray | None = None,
    k_weights: np.ndarray | None = None,
    verbose: bool = True,
    bispinor: bool = False,
    gamma_mode: str = "charge",
    orbit_id: np.ndarray | None = None,
    tol_rel: float | None = None,
    n_point_budget: int | None = None,
    sketch_rows: int = 0,
    sketch_block: int = 0,
    sketch_gamma: float = GAMMA_DEFAULT,
    seed: int = 0,
):
    """End-to-end pruning: WFN faces -> sketch -> orbit-blocked QRCP -> keep.

    The centroid driver's prune: windows, k weights and band norms define
    the feature Gram; the budget is in points and only whole orbits are
    delivered; an uncertifiable selection refuses
    (:func:`centroid.candidates.refuse_unless_select_certified`).

    ``sketch_rows`` (``r'``; 0: :func:`sketch_rows_default`) must be at least
    the point budget: a rank-``r'`` sketch cannot certify more directions.
    ``sketch_block`` is the orbits per block (0: :func:`sketch_block_default`);
    ``sketch_gamma`` the in-block acceptance cut; ``seed`` the PRNG seed.
    ``gamma_mode='transverse'`` (``bispinor=True``) prunes the current
    channel's pool on the stacked-current Gram, with unit band weights.

    Returns ``(keep_idx, rank, d_final, d_taken, trR_over_trG, psd_info,
    unpicked)``.  ``rank`` counts directions above the floor ``tol_rel *
    max d0`` and is estimated on the sketch; ``d_final`` is the unbiased
    residual ``||Y[:, a]||^2 r'/(r' - t)`` on the host (zero on picked
    points); ``trR_over_trG`` is the residual trace ratio at each block
    boundary; ``psd_info = (0.0, -1, -1)`` (PSD by construction);
    ``unpicked`` the largest never-picked residual over the floor.
    """
    mode = str(gamma_mode).strip().lower()
    if mode not in GAMMA_MODES:
        raise ValueError(f"gamma_mode must be one of {GAMMA_MODES}; got {gamma_mode!r}")
    if mode == "transverse" and not bispinor:
        raise ValueError("the transverse (current) sketch needs the four-component "
                         "bispinor carrier (--density-mode current)")
    if mode == "transverse" and band_norms is not None:
        raise ValueError("the transverse sketch weighs every band in its windows "
                         "by one; band_norms must be None")
    if not 0.0 < float(sketch_gamma) <= 1.0:
        raise ValueError(f"--sketch-gamma must lie in (0, 1]; got {sketch_gamma}")
    dist.require_axes(mesh, dist.MESH_AXES, "prune_candidates_by_sketch")
    M = int(np.asarray(cand_idx).shape[0])
    left = (int(band_range_left[0]), int(band_range_left[1]))
    right = (int(band_range_right[0]), int(band_range_right[1]))
    n_tot = int(wfn.nbands)
    if left[1] > n_tot or right[1] > n_tot:
        raise ValueError(f"wfn.nbands={n_tot} < max(left={left[1]}, right={right[1]})")
    check_pair_space_window(wfn, max(left[1], right[1]))
    budget = min(int(n_point_budget if orbit_id is not None and n_point_budget
                     is not None else n_keep), M)
    n_rows = int(sketch_rows) if int(sketch_rows) > 0 else sketch_rows_default(budget)
    if n_rows < budget:
        raise ValueError(f"--sketch-rows {n_rows} is below the point budget {budget}: "
                         f"a rank-{n_rows} sketch cannot certify {budget} directions")
    n_rows_pad = sketch_row_carrier(n_rows, mesh)
    if orbit_id is None:
        dense_id = np.arange(M, dtype=np.int32)
        n_groups = M
    else:
        _, dense_id = np.unique(np.asarray(orbit_id), return_inverse=True)
        dense_id = dense_id.astype(np.int32)
        n_groups = int(dense_id.max()) + 1
    sizes = np.bincount(dense_id, minlength=n_groups)
    s_max = int(sizes.max())
    from runtime.padding import padded_mu_extent
    from lxkit import memory
    from common.gpu_utils import device_budget_bytes
    device_budget_bytes()
    raw_room = int(memory.room(bucketed=False))
    if "budget" in memory.run():
        live_room = memory.room(bucketed=True)
    else:
        live_room = None
    n_slots = (int(sketch_block) if int(sketch_block) > 0
               else sketch_block_default(s_max, n_rows_pad, room_bytes=live_room))
    n_slots = max(1, min(n_slots, n_groups))

    m_pad = padded_mu_extent(M, mesh)
    ns = 4 if bispinor else int(wfn.nspinor)
    per_k = _batch_bytes_per_k(mesh, ns=ns, m_pad=m_pad, left=left, right=right,
                               ngkmax=int(wfn.ngkmax))
    star_plan = candidate_star_wedge_plan(wfn, sym, cand_idx, k_weights, per_k)
    k_batch = (star_plan.k_batch if star_plan is not None
               else candidate_k_schedule(wfn, sym, k_weights, per_k)[4])
    m_b = n_slots * s_max
    proposal = _memory_proposal(mesh, n_rows_pad=n_rows_pad, m_pad=m_pad, ns=ns,
                                nb_r=right[1] - right[0],
                                faces_per_rank=per_k * k_batch, m_b=m_b)
    memory.admit("kmeans candidate sketch (proposal)", proposal, raw_room)
    terms = proposal.terms()
    log.debug(f"[centroid-sketch] state=start candidates={M} groups={n_groups} "
              f"point_budget={budget} rows={n_rows} row_carrier={n_rows_pad} "
              f"block_orbits={n_slots} block_columns={m_b} gamma={float(sketch_gamma):g} "
              f"channel={mode} "
              f"seed={int(seed)} proposal_GiB/rank: operands="
              f"{terms['operands'] / 2**30:.2f} "
              f"(sketch {_C128 * n_rows_pad * m_pad / mesh.size / 2**30:.2f}) "
              f"workspace={terms['xla'] / 2**30:.2f}")

    t0 = time.perf_counter()
    with timing.section("prune.sketch"):
        Y = build_sketch_q0_via_loadwfns(
            wfn, sym, cand_idx, mesh, n_rows=n_rows, seed=int(seed),
            band_range_left=left, band_range_right=right, band_norms=band_norms,
            k_weights=k_weights, bispinor=bispinor, gamma_mode=mode,
            verbose=verbose, room_bytes=raw_room)
    t1 = time.perf_counter()
    log.debug(f"[centroid-sketch] phase=build state=done rows={n_rows} "
              f"candidates={M} carrier={m_pad} wall_s={t1 - t0:.3f}")
    with timing.section("prune.select"):
        (piv, rank, d_final, d_taken, trR_over_trG, psd_info, n_blocks,
         d0max) = sketch_block_select(
            Y, mesh, group_id=dense_id, n_groups=n_groups, point_budget=budget,
            n_slots=n_slots, gamma=float(sketch_gamma), n_rows=n_rows,
            tol_rel=tol_rel, verbose=verbose, room_bytes=raw_room)
    t2 = time.perf_counter()
    if piv.size == 0:
        raise RuntimeError(
            f"sketch select REFUSES: point budget {budget} is smaller than every "
            f"complete group (minimum size {int(sizes.min())})")
    keep_idx, _, order, piv_used = emit_complete_groups(cand_idx, dense_id, piv)
    refuse_unless_select_certified(
        piv_used, rank, psd_info, n_keep=int(keep_idx.shape[0]), M=M,
        M_pad=m_pad, orbit_id=None, d0max=d0max, tol_rel=tol_rel)
    peak = _device_peak_bytes()
    host_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    log.debug(f"[centroid-sketch] phase=select state=done blocks={n_blocks} "
              f"orbits={len(order)} points={int(keep_idx.shape[0])}/{budget} "
              f"rank={rank} wall_s={t2 - t1:.3f}")
    log.debug("[centroid-sketch] sketch: PSD by construction "
              "(d = ||Y[:,a]||^2 >= 0); the rank and residuals are read on the "
              f"sketch as d r'/(r'-t) (r'={n_rows} >= budget {budget})")
    log.debug(f"[centroid-sketch] totals wall_s={t2 - t0:.3f} "
              f"device_peak_GiB={'n/a' if peak is None else f'{peak / 2**30:.2f}'} "
              f"host_peak_GiB={host_peak / 2**30:.2f}")
    return (keep_idx, int(rank), d_final, d_taken, trR_over_trG, psd_info,
            unpicked_over_floor(d_final, d0max, tol_rel))


__all__ = [
    "BLOCK_COLUMNS",
    "CAND",
    "GAMMA_DEFAULT",
    "build_sketch_q0_via_loadwfns",
    "prune_candidates_by_sketch",
    "sketch_block_columns",
    "sketch_block_default",
    "sketch_block_select",
    "sketch_from_faces",
    "sketch_from_parent_faces",
    "sketch_row_carrier",
    "sketch_rows_default",
]
